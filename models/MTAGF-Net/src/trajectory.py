"""ITP and PCTP output glucose changes, in units of 30 mg/dL."""
import torch
from torch import nn


def readout(inputs, width, outputs):
    return nn.Sequential(nn.Linear(inputs, width), nn.SiLU(), nn.Dropout(.15),
                         nn.Linear(width, width // 2), nn.SiLU(), nn.Linear(width // 2, outputs))


def itp(key="M2"):
    return readout(141 if key.startswith("M_141") else 215,
                   124 if key == "M_141_cap" else 96, 2 if key == "M_ends" else 12)


class PCTP(nn.Module):
    def __init__(self, key="P_mid50", patients=12):
        super().__init__()
        features = 141 if key.startswith("P_141") else 215
        if key not in ("P_no_ID", "P_141_noID"):
            self.person = nn.Embedding(patients, 8)
            features += 8
        self.readout = readout(features, 123 if key == "P_141_cap" else 96, 2 if key == "P_ends" else 12)

    def forward(self, x, patient_index=None):
        if hasattr(self, "person"):
            embedding = (self.person.weight.mean(0).expand(len(x), -1)
                         if patient_index is None else self.person(patient_index))
            x = torch.cat([x, embedding], 1)
        return self.readout(x)
