import random
import torch
import numpy as np
from tqdm import tqdm
from torch.utils.data import Dataset, DataLoader
from utils.utils import MotionNormalizer

class EvaluationDatasetInterHuman(Dataset):
    def __init__(self,
                 model,
                 dataset,
                 device,
                 batch_size=32,
                 num_workers=9):
        # Configuration variables
        self.normalizer = MotionNormalizer()
        self.model = model.to(device)
        self.model.eval()
        dataloader = DataLoader(dataset,
                                batch_size=batch_size,
                                num_workers=num_workers,
                                shuffle=True)
        self.max_length = dataset.max_length
        self.extended = dataset.extended

        # Indexes of the motions to generate
        idxs = list(range(len(dataset)))
        random.shuffle(idxs)

        # Data structures
        generated_motions = []

        with torch.no_grad():
            for i, data in enumerate(tqdm(dataloader)):
                # Get the data from the data loader
                if self.extended:
                    name, text, motion1, motion2, motion_lens, text_individual1, text_individual2 = data
                else:
                    name, text, motion1, motion2, motion_lens = data
                
                # If data into MM list, duplicate them mm_num_repeats times
                batch = {}

                batch["text"] = list(text)
                batch["motions"] = torch.stack([
                    motion1,
                    motion2,
                ], dim=2)
                if self.extended:
                    batch["text_individual1"] = list(text_individual1)
                    batch["text_individual2"] = list(text_individual2)

                batch["motion_lens"] = motion_lens

                # Predict the motions with the model to be evaluated
                batch = self.model.forward_test(batch)
                motions_output = batch["output"].reshape(batch["output"].shape[0],
                                                         batch["output"].shape[1],
                                                         2,
                                                         -1) # (B, T, 2, D)
                motions_output = self.normalizer.backward(
                    motions_output.cpu().detach().numpy()) # (B, T, 2, D)

                # Padding the motions to the max_length
                B,T = motions_output.shape[0], motions_output.shape[1]
                if T < self.max_length:
                    padding_len = self.max_length - T
                    D = motions_output.shape[-1]
                    padding_zeros = np.zeros((B, padding_len, 2, D))
                    motions_output = np.concatenate((motions_output, padding_zeros), axis=1)
                assert motions_output.shape[1] == self.max_length

                # Save the generated motions
                if self.extended:
                    sub_dicts = []
                    for i in range(B):
                        sub_dict = {
                            'motion1': motions_output[i, :,0],
                            'motion2': motions_output[i, :,1],
                            'motion_lens': motion_lens[i],
                            'text': text[i],
                            'text_individual1': text_individual1[i],
                            'text_individual2': text_individual2[i],
                        }
                        sub_dicts.append(sub_dict)
                    generated_motions.extend(sub_dicts)

                else:
                    sub_dicts = []
                    for i in range(B):
                        sub_dict = {
                            'motion1': motions_output[i, :,0],  # motions_output in [b, l, 2, d]
                            'motion2': motions_output[i, :,1],
                            'motion_lens': motion_lens[i],
                            'text': text[i],
                        }
                        sub_dicts.append(sub_dict)
                    generated_motions.extend(sub_dicts)

        self.generated_motions = generated_motions

    def __len__(self):
        return len(self.generated_motions)

    def __getitem__(self, item):
        data = self.generated_motions[item]

        # Return the data, if dataset extended also return individual descriptions
        if self.extended:
            motion1, motion2, motion_lens, text, text_individual1, text_individual2 = data['motion1'], data['motion2'], data['motion_lens'], data['text'], data['text_individual1'], data['text_individual2']
            return "generated", text, motion1, motion2, motion_lens, text_individual1, text_individual2
        else:
            motion1, motion2, motion_lens, text = data['motion1'], data['motion2'], data['motion_lens'], data['text']
            return "generated", text, motion1, motion2, motion_lens


class MMGeneratedDatasetInterHuman(Dataset):
    def __init__(self,
                 model,
                 dataset,
                 device,
                 mm_num_samples=100,
                 mm_num_repeats=30):
        # Configuration variables
        self.normalizer = MotionNormalizer()
        self.model = model.to(device)
        self.model.eval()
        dataloader = DataLoader(dataset,
                                batch_size=1,
                                num_workers=0,
                                shuffle=True)
        self.max_length = dataset.max_length
        self.extended = dataset.extended

        # Indexes of the motions to generate
        idxs = list(range(len(dataset)))
        random.shuffle(idxs)
        mm_idxs = idxs[:mm_num_samples]

        # Data structures
        mm_generated_motions = []

        with torch.no_grad():
            for i, data in tqdm(enumerate(dataloader)):
                # Get the data from the data loader
                if self.extended:
                    name, text, motion1, motion2, motion_lens, text_individual1, text_individual2 = data
                else:
                    name, text, motion1, motion2, motion_lens = data
                
                # If data into MM list, duplicate them mm_num_repeats times
                batch = {}
                if i in mm_idxs:
                    batch["text"] = list(text) * mm_num_repeats
                    if self.extended:
                        batch["text_individual1"] = list(text_individual1) * mm_num_repeats
                        batch["text_individual2"] = list(text_individual2) * mm_num_repeats
                else:
                    continue
                    batch["text"] = list(text)
                    if self.extended:
                        batch["text_individual1"] = list(text_individual1)
                        batch["text_individual2"] = list(text_individual2)

                batch["motion_lens"] = torch.repeat_interleave(motion_lens, mm_num_repeats, dim=0)
                batch["motions"] = torch.stack([
                    motion1,
                    motion2,
                ], dim=2)
                batch["motions"] = torch.cat([batch["motions"]] * mm_num_repeats, dim=0)

                # Predict the motions with the model to be evaluated
                batch = self.model.forward_test(batch)
                motions_output = batch["output"].reshape(batch["output"].shape[0],
                                                         batch["output"].shape[1],
                                                         2,
                                                         -1)
                motions_output = self.normalizer.backward(
                    motions_output.cpu().detach().numpy())

                # Padding the motions to the max_length
                B,T = motions_output.shape[0], motions_output.shape[1]
                if T < self.max_length:
                    padding_len = self.max_length - T
                    D = motions_output.shape[-1]
                    padding_zeros = np.zeros((B, padding_len, 2, D))
                    motions_output = np.concatenate((motions_output, padding_zeros), axis=1)
                assert motions_output.shape[1] == self.max_length

                # Save the generated motions
                if self.extended:
                    if i in mm_idxs:
                        mm_sub_dict = {
                            'mm_motions': motions_output,
                            'motion_lens': motion_lens[0],
                            'text': text[0],
                            'text_individual1': text_individual1[0],
                            'text_individual2': text_individual2[0],
                        }
                        mm_generated_motions.append(mm_sub_dict)
                else:
                    if i in mm_idxs:
                        mm_sub_dict = {
                            'mm_motions': motions_output,  # [sbmm, l, 2, d]
                            'motion_lens': motion_lens[0],
                            'text': text[0],
                        }
                        mm_generated_motions.append(mm_sub_dict)
        self.mm_generated_motions = mm_generated_motions

        
    def __len__(self):
        return len(self.mm_generated_motions)
    
    def __getitem__(self, item):
        data = self.mm_generated_motions[item]
        mm_motions = data['mm_motions']
        motion_lens = data['motion_lens']
        mm_motions1 = mm_motions[:,:,0]
        mm_motions2 = mm_motions[:,:,1]
        text = data['text']
        motion_lens = np.array([motion_lens]*mm_motions1.shape[0])

        # If dataset extended also return individual descriptions
        if self.extended:
            text_individual1 = data['text_individual1']
            text_individual2 = data['text_individual2']
            return "mm_generated", text, mm_motions1, mm_motions2, motion_lens, text_individual1, text_individual2
        else:
            return "mm_generated", text, mm_motions1, mm_motions2, motion_lens


