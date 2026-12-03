"""汇总归一化动作的 Box 裁剪情况，供训练与评估共用。"""

import numpy as np


class ActionClipStats:
    """统计环境 Box 对动作向量及分量的裁剪比例，用于对照实际执行。"""
    def __init__(self):
        self.samples=self.components=self.clipped_vectors=self.clipped_components=0
        self.raw_abs_max=self.applied_abs_max=0.

    def observe(self,raw,applied,low,high):
        raw,applied=np.asarray(raw).reshape(-1,3),np.asarray(applied).reshape(-1,3)
        if not np.isfinite(raw).all() or not np.isfinite(applied).all():
            raise FloatingPointError('Non-finite PPO action')
        if not np.array_equal(applied,np.clip(raw,low,high)):
            raise ValueError('Actual PPO env action differs from stock Box clipping')
        clipped=(raw<low)|(raw>high)
        self.samples+=len(raw);self.components+=raw.size
        self.clipped_vectors+=int(np.any(clipped,axis=1).sum());self.clipped_components+=int(clipped.sum())
        self.raw_abs_max=max(self.raw_abs_max,float(np.abs(raw).max()))
        self.applied_abs_max=max(self.applied_abs_max,float(np.abs(applied).max()))

    def summary(self):
        return dict(samples=self.samples,clipped_vectors=self.clipped_vectors,clipped_components=self.clipped_components,
            vector_fraction=self.clipped_vectors/self.samples if self.samples else None,
            component_fraction=self.clipped_components/self.components if self.components else None,
            raw_abs_max=self.raw_abs_max,applied_abs_max=self.applied_abs_max)
