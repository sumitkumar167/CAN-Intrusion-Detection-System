"""Parse and validate HCRL CSV records, preserving recording boundaries."""
import math
from collections import Counter
from pathlib import Path

FILES = {'DoS': 'DoS_dataset.csv', 'Fuzzy': 'Fuzzy_dataset.csv', 'Gear': 'gear_dataset.csv', 'RPM': 'RPM_dataset.csv'}
FEATURES = ['can_id', 'dlc'] + [f'b{i}' for i in range(8)] + ['dt_prev', 'dt_same_id']


def parse_line(line):
    parts = [x.strip() for x in line.split(',')]
    if len(parts) < 4:
        raise ValueError('too_few_fields')
    if parts[-1] not in {'R', 'T'}:
        raise ValueError('invalid_label')
    try:
        timestamp, can_id, dlc = float(parts[0]), int(parts[1], 16), int(parts[2])
        payload = [int(x, 16) for x in parts[3:-1]]
    except ValueError:
        raise ValueError('invalid_numeric_field') from None
    if not math.isfinite(timestamp):
        raise ValueError('invalid_timestamp')
    if not 0 <= can_id <= 0x1fffffff:
        raise ValueError('invalid_can_id')
    if not 0 <= dlc <= 8:
        raise ValueError('invalid_dlc')
    if len(payload) != dlc:
        raise ValueError('payload_length_mismatch')
    if any(not 0 <= b <= 255 for b in payload):
        raise ValueError('invalid_payload_byte')
    return timestamp, can_id, dlc, payload, int(parts[-1] == 'T')


def validate(path):
    counts = Counter(); previous = None; first = None; last = None; attack_first = None; attack_last = None
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            counts['total_rows'] += 1
            try:
                timestamp, _, _, _, label = parse_line(line)
            except ValueError as e:
                counts[str(e)] += 1
                continue
            if previous is not None and timestamp < previous:
                counts['out_of_order_timestamp'] += 1
            previous = timestamp
            first = timestamp if first is None else first
            last = timestamp
            if label:
                attack_first = timestamp if attack_first is None else attack_first
                attack_last = timestamp
            counts['attack' if label else 'normal'] += 1
    return dict(counts), {'first_timestamp': first, 'last_timestamp': last, 'first_attack': attack_first, 'last_attack': attack_last}


def load_recording(path, name):
    """Compute causal features over a complete recording. Invalid/order errors fail closed."""
    import pandas as pd
    rows = []; previous = None; last_by_id = {}
    with Path(path).open(encoding='utf-8') as f:
        for line_number, line in enumerate(f, 1):
            try:
                t, can_id, dlc, payload, label = parse_line(line)
            except ValueError as e:
                raise ValueError(f'{path}:{line_number}: {e}') from e
            if previous is not None and t < previous:
                raise ValueError(f'{path}:{line_number}: timestamps out of order')
            dt = 0.0 if previous is None else t - previous
            same = 0.0 if can_id not in last_by_id else t - last_by_id[can_id]
            rows.append((can_id, dlc, *(payload + [0] * (8-dlc)), dt, same, label))
            previous = t; last_by_id[can_id] = t
    df = pd.DataFrame.from_records(rows, columns=FEATURES + ['label'])
    df['recording'] = name
    return df


def sampled_recording(path, name, cap, seed):
    """Split chronologically and sample each segment with a reservoir."""
    import random
    import pandas as pd

    if cap < 1:
        raise ValueError("Sample cap must be positive")

    # First pass: count rows so we can calculate chronological boundaries.
    with Path(path).open(encoding="utf-8") as file:
        total = sum(1 for _ in file)

    if total < 10:
        raise ValueError(f"{path}: too few rows for splitting")

    boundaries = (
        int(total * 0.6),
        int(total * 0.7),
        int(total * 0.8),
    )

    split_names = ("train", "validation", "test", "late_traffic")
    reservoirs = [[], [], [], []]
    seen = [0, 0, 0, 0]
    full_counts = [Counter() for _ in split_names]

    rng = random.Random(seed)
    previous = None
    last_by_id = {}

    # Second pass: calculate timing features before sampling.
    with Path(path).open(encoding="utf-8") as file:
        for index, line in enumerate(file):
            try:
                timestamp, can_id, dlc, payload, label = parse_line(line)
            except ValueError as error:
                raise ValueError(
                    f"{path}:{index + 1}: {error}"
                ) from error

            if previous is not None and timestamp < previous:
                raise ValueError(
                    f"{path}:{index + 1}: timestamps out of order"
                )

            if index < boundaries[0]:
                split = 0
            elif index < boundaries[1]:
                split = 1
            elif index < boundaries[2]:
                split = 2
            else:
                split = 3

            dt_prev = 0.0 if previous is None else timestamp - previous
            dt_same_id = (
                0.0
                if can_id not in last_by_id
                else timestamp - last_by_id[can_id]
            )

            padded_payload = payload + [0] * (8 - dlc)

            row = (
                can_id,
                dlc,
                *padded_payload,
                dt_prev,
                dt_same_id,
                label,
                name,
                index,
            )

            previous = timestamp
            last_by_id[can_id] = timestamp

            seen[split] += 1
            full_counts[split][label] += 1

            # Reservoir sampling gives each row in this split an equal
            # chance of being included without storing the entire split.
            reservoir = reservoirs[split]

            if len(reservoir) < cap:
                reservoir.append(row)
            else:
                position = rng.randrange(seen[split])
                if position < cap:
                    reservoir[position] = row

    frames = []

    for split_index, rows in enumerate(reservoirs):
        rows.sort(key=lambda row: row[-1])

        frame = pd.DataFrame.from_records(
            rows,
            columns=FEATURES + ["label", "recording", "row_index"],
        )

        # Train, validation, and test need both classes.
        # Late traffic may legitimately contain only normal frames.
        if split_index < 3 and frame["label"].nunique() < 2:
            raise ValueError(
                f"{name} {split_names[split_index]} has fewer than "
                "two sampled classes; increase --cap or inspect the data"
            )

        frames.append(frame)

    starts = (0, *boundaries)
    ends = (*boundaries, total)
    manifest = []

    for index, split_name in enumerate(split_names):
        manifest.append({
            "recording": name,
            "split": split_name,
            "total": seen[index],
            "normal": full_counts[index][0],
            "attack": full_counts[index][1],
            "sampled": len(frames[index]),
            "sampled_normal": int((frames[index].label == 0).sum()),
            "sampled_attack": int((frames[index].label == 1).sum()),
            "start_row": starts[index],
            "end_row_exclusive": ends[index],
        })

    return frames, manifest
