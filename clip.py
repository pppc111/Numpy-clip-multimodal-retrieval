import json
import math
from pathlib import Path
import numpy as np
from preprocess_image import PreprocessImage
from preprocess_text import PreprocessText
from image_encoder import ImageEncoder
from text_encoder import TextEncoder


class CLIP:
    def __init__(self, path=None):
        """Provided: Load only the fine-tuned OpenCLIP parameters and original BPE."""
        if path is None:
            path = Path(__file__).resolve().parent / 'openclip.npz'
        self.weights = {}
        with np.load(path, allow_pickle=False) as data:
            self.metadata = json.loads(str(data['metadata']))
            merges = data['bpe_merges'].tolist()
            for key in data.files:
                if key not in ('metadata', 'format_version', 'bpe_merges'):
                    self.weights[key] = data[key]
        self.preprocess_image = PreprocessImage()
        self.preprocess_text = PreprocessText(merges)
        self.image_encoder = ImageEncoder(self.weights)
        self.text_encoder = TextEncoder(self.weights)

    def encode_image(self, path):
        return self.image_encoder(self.preprocess_image(path))

    def encode_text(self, text):
        return self.text_encoder(self.preprocess_text(text))

    def similarity(self, images, texts):
        """TODO-08: Compare normalized image/text vectors; return [N,M]."""
        # Step 1: Transpose text vectors; [M,512] -> [512,M]. (provided)
        transposed = texts.T    #把每条文本特征作为一列。

        # Step 2: Multiply images [N,512] by texts [512,M] to obtain cosine scores. [TODO-08]
        # 填 Step 2：[N,512] @ [512,M] 得到 [N,M]。
        # 两侧特征已单位化，因此每个点积是对应图文的余弦相似度。
        return images @ transposed

    def contrastive_loss(self, images, texts):
        """TODO-09: Average image-to-text/text-to-image cross-entropy for B pairs."""
        # Step 1: Compute paired-batch cosine similarities; [B,B]. [TODO-09]
        # 填 Step 1：同一配对批次大小都是 B，所以结果是方阵。
        scores = self.similarity(images, texts)

        # Step 2: Exponentiate the learned inverse-temperature parameter. (provided)
        # 已给 Step 2：将参数从对数尺度还原成正的缩放因子。
        scale = np.exp(self.weights['logit_scale'])

        # Step 3: Multiply cosine scores by this scale to obtain logits; [B,B]. [TODO-09]
        # 填 Step 3：统一缩放余弦分数，作为交叉熵的 logits。
        logits = scores * scale

        # 已给 Step 4：原矩阵按行做图搜文，转置后按行做文搜图。
        # Step 4: Process both retrieval directions (loop scaffold provided).
        # For either direction, row i's correct candidate is column i.
        losses = []
        for direction in (logits, logits.T):
            # Step 5: Subtract each row's maximum for numerical stability. (provided)
            row_max = direction.max(axis=1, keepdims=True)
            shifted = direction - row_max

            # Step 6: Exponentiate, then sum over candidates in each row; [B]. [TODO-09]
            # 填 Step 6：沿列统计一行所有候选的指数和。
            row_sums = np.exp(shifted).sum(axis=1)

            # Step 7: Use standard-library log(sum) minus the correct-pair logit. [TODO-09]
            # -log(p_correct) = log(sum(exp(shifted))) - shifted[i,i].
            # 填 Step 7：正例在同下标的对角线上。
            # -ln(exp(正例分数) / 指数和) = ln(指数和) - 正例分数。
            row_losses = [math.log(float(total)) - float(shifted[index, index])
                          for index, total in enumerate(row_sums)]

            # Step 8: Average row losses for this retrieval direction. [TODO-09]
            # 填 Step 8：先平均同一方向的 B 行，再记下这一方向的结果。
            losses.append(sum(row_losses) / len(row_losses))

        # Step 9: Average the two directions and return a Python scalar. [TODO-09]
        # 填 Step 9：退出方向循环后再平均两个结果，返回 Python float。
        return sum(losses) / len(losses)

    def rank(self, scores):
        """Provided: Rank candidates using Python's stable basic list sorting."""
        # Step 1: Create candidate indices using the standard range/list functions.
        order = list(range(len(scores)))

        # Step 2: Sort indices by descending score; stable ties keep original order.
        order.sort(key=lambda index: -float(scores[index]))

        # Step 3: Return integer indices; order[:5] gives Top-5.
        return np.array(order, dtype='int64')
