"""FP32 Hush model for the external vLLM benchmark, one hop per stream."""

import json
import math
from pathlib import Path
import sys

import torch
from torch import nn
from torch.nn import functional as F


class HushStep(nn.Module):
    """Weights from monitor_export. Each row carries its own causal and GRU state.

    The first hop starts with zeros after the 160 features. For each later hop
    copy output[:, 672:] to input[:, 160:] for the corresponding streams.
    """

    def __init__(self, directory):
        super().__init__()
        directory = Path(directory)
        index = json.loads((directory / "graph.json").read_text(encoding="utf-8"))
        if sys.byteorder != "little":
            raise ValueError("graph.bin requires a little-endian host")
        weights = torch.frombuffer(bytearray((directory / "graph.bin").read_bytes()),
                                   dtype=torch.float32)

        def bind(name, key, *shape):
            offset, count = index[key]
            if (type(offset) is not int or type(count) is not int or
                    offset < 0 or count != math.prod(shape) or offset + count > weights.numel()):
                raise ValueError(f"Invalid Hush weight {key} for shape {shape}")
            # The local graph export is the only checkpoint.
            self.register_buffer(name, weights[offset:offset + count].view(shape),
                                 persistent=False)

        def conv(name, key, *shape):
            bind(name + "_w", key + ".1", *shape)
            bind(name + "_b", key + ".2", shape[0])

        conv("front", "enc.17", 16, 1, 3, 3)
        bind("spec", "enc.45.1", 16, 1, 3, 3)
        conv("mix", "enc.46", 16, 16, 1)
        for name, graph, node in (
            ("e1", "enc", 19), ("e2", "enc", 22), ("e3", "enc", 25),
            ("c1", "enc", 48), ("d3", "erb", 84), ("d2", "erb", 90),
            ("d1", "erb", 96),
        ):
            bind(name + "_depth", f"{graph}.{node}.1", 16, 1, 3)
            conv(name, f"{graph}.{node + 1}", 16, 16, 1)
        for name, node in (("s3", 81), ("s2", 87), ("s1", 93), ("s0", 99)):
            conv(name, f"erb.{node}", 16, 16, 1)
        conv("mask", "erb.102", 1, 16, 3)
        conv("df_skip", "df.56", 10, 16, 1)

        # The Einsum matrices are stored as [group, input, output].
        bind("spec_proj", "enc.74.1", 16, 32, 8)
        bind("enc_in", "enc.108.1", 128, 256)
        bind("enc_out", "enc.146.1", 256, 128)
        bind("erb_in", "erb.23.1", 128, 256)
        bind("erb_out", "erb.61.1", 256, 128)
        bind("df_in", "df.14.1", 8, 16, 32)
        bind("df_out", "df.73.1", 256, 640)
        for i, key in enumerate(("enc.128", "erb.43", "df.38", "df.45", "df.52")):
            bind(f"gru{i}_w", key + ".1", 768, 256)
            bind(f"gru{i}_r", key + ".2", 768, 256)
            bind(f"gru{i}_b", key + ".3", 2, 768)

    @staticmethod
    def _grouped(x, w):
        grouped = x.reshape(x.shape[0], w.shape[0], w.shape[1]).transpose(0, 1)
        return F.relu(torch.bmm(grouped, w).transpose(0, 1).flatten(1))

    def _gru(self, i, x, prev):
        # ONNX gate order z, r, h with linear_before_reset=1. The recurrent
        # candidate bias is multiplied by the reset gate along with R @ prev.
        b = getattr(self, f"gru{i}_b")
        wz, wr, wh = F.linear(x, getattr(self, f"gru{i}_w"), b[0]).chunk(3, -1)
        rz, rr, rh = F.linear(prev, getattr(self, f"gru{i}_r"), b[1]).chunk(3, -1)
        z = torch.sigmoid(wz + rz)
        candidate = torch.tanh(wh + torch.sigmoid(wr + rr) * rh)
        return z * prev + (1 - z) * candidate

    def _mix(self, name, x):
        return F.relu(F.conv1d(x, getattr(self, name + "_w"), getattr(self, name + "_b")))

    def _separable(self, name, x, stride=1, up=False):
        depth = getattr(self, name + "_depth")
        if up:
            x = F.conv_transpose1d(x, depth, stride=2, padding=1, output_padding=1, groups=16)
        else:
            x = F.conv1d(x, depth, stride=stride, padding=1, groups=16)
        return self._mix(name, x)

    def forward(self, packed):
        if packed.ndim != 2 or packed.shape[1] != 1760 or packed.dtype != torch.float32:
            raise ValueError("HushStep requires a float32 [N, 1760] tensor")
        n = packed.shape[0]
        # Each spectral channel (real, imaginary) has its own 2-frame history.
        erb = torch.cat((packed[:, 160:224].reshape(n, 1, 2, 32),
                         packed[:, :32].reshape(n, 1, 1, 32)), dim=2)
        spec = torch.cat((packed[:, 224:480].reshape(n, 2, 2, 64),
                          packed[:, 32:160].reshape(n, 2, 1, 64)), dim=2)
        prev = packed[:, 480:].reshape(n, 5, 256)

        e0 = F.relu(F.conv2d(erb, self.front_w, self.front_b, padding=(0, 1))).squeeze(2)
        e1 = self._separable("e1", e0, stride=2)
        e2 = self._separable("e2", e1, stride=2)
        e3 = self._separable("e3", e2)
        c0 = self._mix("mix", F.conv2d(spec, self.spec, padding=(0, 1), groups=2).squeeze(2))
        c1 = self._separable("c1", c0, stride=2)
        encoded = self._grouped(c1.transpose(1, 2), self.spec_proj) + e3.transpose(1, 2).flatten(1)
        h0 = self._gru(0, F.relu(encoded @ self.enc_in), prev[:, 0])
        embedding = F.relu(h0 @ self.enc_out)

        h1 = self._gru(1, F.relu(embedding @ self.erb_in), prev[:, 1])
        x = F.relu(h1 @ self.erb_out).reshape(n, 8, 16).transpose(1, 2)
        x = self._separable("d3", x + self._mix("s3", e3))
        x = self._separable("d2", x + self._mix("s2", e2), up=True)
        x = self._separable("d1", x + self._mix("s1", e1), up=True)
        x = x + self._mix("s0", e0)
        mask = torch.sigmoid(F.conv1d(x, self.mask_w, self.mask_b, padding=1)).flatten(1)

        h2 = self._gru(2, self._grouped(embedding, self.df_in), prev[:, 2])
        h3 = self._gru(3, h2, prev[:, 3])
        h4 = self._gru(4, h3, prev[:, 4])
        coefs = torch.tanh(h4 @ self.df_out) + self._mix("df_skip", c0).transpose(1, 2).flatten(1)
        return torch.cat((mask, coefs, erb[:, :, 1:].flatten(1), spec[:, :, 1:].flatten(1),
                          h0, h1, h2, h3, h4), dim=1)
