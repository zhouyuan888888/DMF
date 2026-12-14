import copy
import numpy as np
import torch

from eval.interhuman.datasets import EvaluationDatasetInterHuman, MMGeneratedDatasetInterHuman
from datasets.interhuman import InterHuman
from eval.interhuman.models import InterCLIP
from torch.utils.data import DataLoader

def get_dataset_motion_loader(opt,
                              batch_size,
                              num_samples=-1):
    opt = copy.deepcopy(opt)
    if opt.NAME == 'interhuman':
        print('Loading dataset %s ...' % opt.NAME)
        
        dataset = InterHuman(opt, num_samples=num_samples)
        dataloader = DataLoader(dataset,
                                batch_size=batch_size,
                                num_workers=0,
                                drop_last=True,
                                shuffle=True)
    else:
        raise KeyError('Dataset not Recognized !!')

    print('Ground Truth Dataset Loading Completed!!!')
    return dataloader, dataset


def get_motion_loader(batch_size,
                      model,
                      ground_truth_dataset,
                      device,
                      mm_num_samples,
                      mm_num_repeats,
                      num_workers=8,
                      is_mm=True):
    dataset = EvaluationDatasetInterHuman(model, 
                                          ground_truth_dataset, 
                                          device=device,
                                          batch_size=32, 
                                          num_workers=num_workers)
    if is_mm:
        mm_dataset = MMGeneratedDatasetInterHuman(model=model, 
                                                  dataset=ground_truth_dataset,
                                                  device=device, 
                                                  mm_num_samples=mm_num_samples, 
                                                  mm_num_repeats=mm_num_repeats)    
        mm_motino_loader = DataLoader(mm_dataset, batch_size=1, num_workers=1)
    else:
        mm_motino_loader = None
    
    motion_loader = DataLoader(dataset, 
                               batch_size=batch_size, 
                               num_workers=num_workers, 
                               drop_last=True, 
                               shuffle=True)

    print('Generated Dataset Loading Completed!!!')

    return motion_loader, mm_motino_loader
    

def build_models(cfg):
    model = InterCLIP(cfg)

    # Load the model from the checkpoint
    checkpoint = torch.load(cfg.CHECKPOINT,
                            map_location="cpu",
                            weights_only=False)
    for k in list(checkpoint["state_dict"].keys()):
        if "model" in k:
            checkpoint["state_dict"][k.replace("model.", "")] = checkpoint["state_dict"].pop(k)
    model.load_state_dict(checkpoint["state_dict"],
                          strict=True)

    return model


class EvaluatorModelWrapper(object):
    def __init__(self,
                 cfg,
                 device):
        self.model = build_models(cfg)
        self.cfg = cfg
        self.device = device
        self.model = self.model.to(device)
        self.model.eval()


    def get_co_embeddings(self, batch_data):
        with torch.no_grad():
            # Extract data from the batch provided by the evaluation datasets 
            extended = len(batch_data) == 7
            if extended:
                name, text, motion1, motion2, motion_lens, text_individual1, text_individual2 = batch_data
            else:
                name, text, motion1, motion2, motion_lens = batch_data
            
            motion1 = motion1.detach().float()  # .to(self.device)
            motion2 = motion2.detach().float()  # .to(self.device)
            motions = torch.cat([
                motion1,
                motion2,
            ], dim=-1)
            motions = motions.detach().to(self.device).float()

            align_idx = np.argsort(motion_lens.data.tolist())[::-1].copy()
            motions = motions[align_idx]
            motion_lens = motion_lens[align_idx]
            text = list(text)
            if extended:
                text_individual1 = list(text_individual1)
                text_individual2 = list(text_individual2)

            # Create padding for the motions
            B, T = motions.shape[:2]
            cur_len = torch.LongTensor([min(T, m_len) for m_len in motion_lens]).to(self.device)
            padded_len = cur_len.max()

            # Create batch for feature prediction
            batch = {}
            batch["text"] = text
            batch["motions"] = motions.reshape(B, T, -1)[:, :padded_len]
            batch["motion_lens"] = motion_lens
            if extended:
                batch["text_individual1"] = text_individual1
                batch["text_individual2"] = text_individual2

            # Motion Encoding
            motion_embedding = self.model.encode_motion(batch)['motion_emb']

            # Text Encoding
            text_embedding = self.model.encode_text(batch)['text_emb'][align_idx]

        return text_embedding, motion_embedding

    def get_motion_embeddings(self, batch_data):
        with torch.no_grad():
            # Extract data from the batch provided by the evaluation datasets
            extended = len(batch_data) == 7
            if extended:
                name, text, motion1, motion2, motion_lens, text_individual1, text_individual2 = batch_data
            else:
                name, text, motion1, motion2, motion_lens = batch_data
            
            motion1 = motion1.detach().float()  # .to(self.device)
            motion2 = motion2.detach().float()  # .to(self.device)
            motions = torch.cat([
                motion1,
                motion2,
            ], dim=-1)
            motions = motions.detach().to(self.device).float()

            align_idx = np.argsort(motion_lens.data.tolist())[::-1].copy()
            motions = motions[align_idx]
            # print(motion_lens, align_idx, '=================')
            motion_lens = motion_lens[align_idx]
            text = list(text)

            # Create padding for the motions
            B, T = motions.shape[:2]
            cur_len = torch.LongTensor([min(T, m_len) for m_len in motion_lens]).to(self.device)
            padded_len = cur_len.max()

            # Create batch for feature prediction
            batch = {}
            batch["text"] = text
            batch["motions"] = motions.reshape(B, T, -1)[:, :padded_len]
            batch["motion_lens"] = motion_lens
            if extended:
                batch["text_individual1"] = text_individual1
                batch["text_individual2"] = text_individual2

            # Motion Encoding
            motion_embedding = self.model.encode_motion(batch)['motion_emb']

        return motion_embedding

        
