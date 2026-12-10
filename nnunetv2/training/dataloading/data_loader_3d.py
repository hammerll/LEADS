import numpy as np
import torch
from threadpoolctl import threadpool_limits
from typing import Union, Tuple, List
from nnunetv2.training.dataloading.base_data_loader import nnUNetDataLoaderBase
from nnunetv2.training.dataloading.nnunet_dataset import nnUNetDataset
from nnunetv2.training.dataloading.text_utils import TextTokenizer
from nnunetv2.utilities.label_handling.label_handling import LabelManager
import re
class nnUNetDataLoader3D(nnUNetDataLoaderBase):
    def __init__(
        self,
        data: nnUNetDataset,
        batch_size: int,
        patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
        final_patch_size: Union[List[int], Tuple[int, ...], np.ndarray],
        label_manager: LabelManager,
        oversample_foreground_percent: float = 0.0,
        sampling_probabilities: Union[List[int], Tuple[int, ...], np.ndarray] = None,
        pad_sides: Union[List[int], Tuple[int, ...], np.ndarray] = None,
        probabilistic_oversampling: bool = False,
        transforms=None,
        #
        # new, child-specific arguments:
        tokenizer=None,
        report_mapping=None
    ):
        # Pass the appropriate arguments on to the parent
        super().__init__(
            data,
            batch_size,
            patch_size,
            final_patch_size,
            label_manager,
            oversample_foreground_percent=oversample_foreground_percent,
            sampling_probabilities=sampling_probabilities,
            pad_sides=pad_sides,
            probabilistic_oversampling=probabilistic_oversampling,
            transforms=transforms
        )
        # Then store the child-specific ones
        self.tokenizer = tokenizer
        self.report_mapping = report_mapping
        self.seg_token = getattr(self, 'seg_token', '<SEG>')

    def generate_train_batch(self):
        selected_keys = self.get_indices()

        data_all = np.zeros(self.data_shape, dtype=np.float32)
        seg_all = np.zeros(self.seg_shape, dtype=np.int16)
        case_properties = []
        text_tokens = []
        #text_split_tokens = []     # (4, L)
        SEG_TOKEN = "<SEG>"
        self.report_fields = ['intent', 't_stage', 'n_stage', 'location']
        #'sex', 'age', 'intent','t_stage', 'n_stage', 'location''size'

        for j, i in enumerate(selected_keys):
            # oversampling foreground will improve stability of model training, especially if many patches are empty
            # (Lung for example)
            force_fg = self.get_do_oversample(j)

            # ---------------------------
            # Text-related part (replaced)
            # ---------------------------
            if self.report_mapping is not None and i in self.report_mapping:
                raw_text = self.report_mapping[i]

                full_str = self._build_text_from_report(
                    raw_text,
                    fields_to_use=self.report_fields,
                    seg_token=SEG_TOKEN
                )

                # Optional debug
                #print(f"[text] key={i} -> {full_str}")

                if self.tokenizer is not None:
                    tokenized = self.tokenizer(
                        full_str,
                        max_length=64,
                        padding='max_length',
                        truncation=True,
                        return_tensors='pt',
                        return_attention_mask=False
                    )
                    tokens = tokenized["input_ids"].squeeze(0)
                else:
                    tokens = torch.zeros(64, dtype=torch.long)
            else:
                tokens = torch.zeros(64, dtype=torch.long)

            text_tokens.append(tokens)



            data, seg, properties = self._data.load_case(i)
            case_properties.append(properties)

            if 'class_locations' not in properties:
                raise RuntimeError(f"Case {i}  class_locations！。")

            # If we are doing the cascade then the segmentation from the previous stage will already have been loaded by
            # self._data.load_case(i) (see nnUNetDataset.load_case)

            shape = data.shape[1:]
            dim = len(shape)

            bbox_lbs, bbox_ubs = self.get_bbox(shape, force_fg, properties['class_locations'])

            # whoever wrote this knew what he was doing (hint: it was me). We first crop the data to the region of the
            # bbox that actually lies within the data. This will result in a smaller array which is then faster to pad.
            # valid_bbox is just the coord that lied within the data cube. It will be padded to match the patch size
            # later
            valid_bbox_lbs = np.clip(bbox_lbs, a_min=0, a_max=None)
            valid_bbox_ubs = np.minimum(shape, bbox_ubs)

            # At this point you might ask yourself why we would treat seg differently from seg_from_previous_stage.
            # Why not just concatenate them here and forget about the if statements? Well that's because segneeds to
            # be padded with -1 constant whereas seg_from_previous_stage needs to be padded with 0s (we could also
            # remove label -1 in the data augmentation but this way it is less error prone)
            this_slice = tuple([slice(0, data.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            data = data[this_slice]

            this_slice = tuple([slice(0, seg.shape[0])] + [slice(i, j) for i, j in zip(valid_bbox_lbs, valid_bbox_ubs)])
            seg = seg[this_slice]

            padding = [(-min(0, bbox_lbs[i]), max(bbox_ubs[i] - shape[i], 0)) for i in range(dim)]
            padding = ((0, 0), *padding)
            data_all[j] = np.pad(data, padding, 'constant', constant_values=0)
            seg_all[j] = np.pad(seg, padding, 'constant', constant_values=-1)



        
        text_tokens = torch.stack(text_tokens)
        #text_split_tokens = torch.stack(text_split_tokens)          # (B, 4, 64)

        if self.transforms is not None:
            with torch.no_grad():
                with threadpool_limits(limits=1, user_api=None):
                    data_all = torch.from_numpy(data_all).float()
                    seg_all = torch.from_numpy(seg_all).to(torch.int16)
                    images = []
                    segs = []
                    for b in range(self.batch_size):
                        tmp = self.transforms(**{'image': data_all[b], 'segmentation': seg_all[b]})
                        images.append(tmp['image'])
                        segs.append(tmp['segmentation'])
                    data_all = torch.stack(images)
                    if isinstance(segs[0], list):
                        seg_all = [torch.stack([s[i] for s in segs]) for i in range(len(segs[0]))]
                    else:
                        seg_all = torch.stack(segs)
                    del segs, images

            return {'data': data_all, 'target': seg_all,'text_tokens': text_tokens, 'keys': selected_keys}


        return {'data': data_all, 'target': seg_all, 'text_tokens': text_tokens, 'keys': selected_keys}

    def _build_text_from_report(self, raw_text: str, fields_to_use: list, seg_token: str = "<SEG>") -> str:
        """
        Unified text reconstruction logic for training / validation / inference.

        Steps:
        - Try to parse the raw report into structured fields using _parse_report
        - Select only the fields specified in fields_to_use
        - Rebuild the text with attribute prefixes, e.g.:
        Gender: male; Age: 55; Intent: definitive; Stage: cT4, N1; Location: upper thoracic; Length: 9.1 cm
        - Do not include Length if it is missing
        - Make Stage strictly follow fields_to_use:
            * ["t_stage"]                -> Stage: cT4
            * ["n_stage"]                -> Stage: N1
            * ["t_stage", "n_stage"]     -> Stage: cT4, N1
            * ["stage"]                  -> Stage: cT4, N1
        - Append <SEG> at the end
        - Fall back to raw_text if parsing fails or no valid field is selected
        """
        rebuilt = None
        if raw_text is None:
            raw_text = ""

        fields = None
        if hasattr(self, "_parse_report") and callable(getattr(self, "_parse_report")):
            try:
                fields, _ = self._parse_report(raw_text)
            except Exception as e:
                print(f"[parse ERROR] text={repr(raw_text)} err={repr(e)}")

        if fields is not None:
            label_map = {
                "sex": "Gender",
                "age": "Age",
                "intent": "Intent",
                "location": "Location",
                "size": "Length",
            }

            pieces = []
            used_stage = False
            fields_to_use_set = set(fields_to_use)

            for k in fields_to_use:
                # Merge t_stage / n_stage / stage into a single Stage field, emitted only once
                if k in ("t_stage", "n_stage", "stage"):
                    if not used_stage:
                        stage_parts = []

                        # If "stage" is used as a global switch, include both t_stage and n_stage
                        if "stage" in fields_to_use_set:
                            if fields.get("t_stage") is not None and str(fields["t_stage"]).strip() != "":
                                stage_parts.append(fields["t_stage"])
                            if fields.get("n_stage") is not None and str(fields["n_stage"]).strip() != "":
                                stage_parts.append(fields["n_stage"])
                        else:
                            # Otherwise, strictly follow fields_to_use
                            if "t_stage" in fields_to_use_set and fields.get("t_stage") is not None and str(fields["t_stage"]).strip() != "":
                                stage_parts.append(fields["t_stage"])
                            if "n_stage" in fields_to_use_set and fields.get("n_stage") is not None and str(fields["n_stage"]).strip() != "":
                                stage_parts.append(fields["n_stage"])

                        if stage_parts:
                            pieces.append(f"Stage: {', '.join(stage_parts)}")

                        used_stage = True
                    continue

                # Handle regular fields
                if k in label_map:
                    v = fields.get(k)
                    if v is not None and str(v).strip() != "":
                        pieces.append(f"{label_map[k]}: {v}")

            rebuilt = "; ".join(pieces) if pieces else None

        if rebuilt is None or rebuilt.strip() == "":
            rebuilt = raw_text

        return (rebuilt + f" {seg_token}").strip()


    def _parse_report(self, rpt: str):
        """
        Parse the raw report string and return:

        fields: dict containing
            sex, age, intent, t_stage, n_stage, location, size (optional)

        sents: list[4]
            [cond_sent, stage_sent, loc_sent, intent_sent]

        Expected input format:
            sex, age, intent, t_stage, n_stage, location[, size]

        Example:
            male, 55 years, definitive, cT4, N1, upper thoracic, 9.1 cm
        """
        if rpt is None:
            rpt = ""

        tokens = [t.strip() for t in rpt.split(",") if t.strip()]
        if len(tokens) < 6:
            raise ValueError(f"Unrecognized report format: {rpt}")

        sex = tokens[0]

        # Keep digits only for age
        age_raw = tokens[1]
        m = re.search(r"\d+", age_raw)
        age = m.group(0) if m else age_raw.strip()

        intent = tokens[2]
        t_stage = tokens[3]
        n_stage = tokens[4]

        rest = tokens[5:]

        # Support mm / cm / ㎝, also forms without spaces such as 9.1cm
        size_regex = re.compile(r"\d+(?:\.\d+)?\s*(?:mm|cm)", re.IGNORECASE)

        if len(rest) == 1:
            location = rest[0]
            size_token = None
        else:
            maybe_size = rest[-1].replace("㎝", "cm").strip()
            if size_regex.fullmatch(maybe_size):
                size_token = maybe_size
                location = ", ".join(rest[:-1]).strip()
            else:
                size_token = None
                location = ", ".join(rest).strip()

        cond_sent = f"{sex}, {age}"
        stage_sent = f"{t_stage}, {n_stage}"
        loc_sent = f"{location}" if size_token is None else f"{location}, {size_token}"
        intent_sent = f"{intent}"

        fields = {
            "sex": sex,
            "age": age,
            "intent": intent,
            "t_stage": t_stage,
            "n_stage": n_stage,
            "location": location,
            "size": size_token,
        }
        sents = [cond_sent, stage_sent, loc_sent, intent_sent]
        return fields, sents


if __name__ == '__main__':
    folder = '/media/fabian/data/nnUNet_preprocessed/Dataset002_Heart/3d_fullres'
    ds = nnUNetDataset(folder, 0)  # this should not load the properties!
    dl = nnUNetDataLoader3D(ds, 5, (16, 16, 16), (16, 16, 16), 0.33, None, None)
    a = next(dl)
