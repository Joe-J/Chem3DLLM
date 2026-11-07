# llamafactory/protein_support/collate.py
import torch
from torch.nn.utils.rnn import pad_sequence

def protein_collate_fn(batch):
    result = {}
    keys = batch[0].keys()
    for key in keys:
        values = [x[key] for x in batch if key in x and x[key] is not None]

        if not values:
            continue

        if key in ["input_ids", "labels"]:
            pad_value = 0 if key == "input_ids" else -100
            result[key] = pad_sequence(values, batch_first=True, padding_value=pad_value)

        elif key in ["protein_embedding", "protein_mask"]:
            result[key] = pad_sequence(values, batch_first=True, padding_value=0)

        elif key in ["protein_insert_index", "condition_split_id"]:
            result[key] = torch.tensor(values, dtype=torch.long)

        else:
            # catch unexpected keys
            try:
                result[key] = torch.stack(values)
            except:
                result[key] = values

    return result
