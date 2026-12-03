# Structure-Aware Light Field Referring Image Segmentation via Epipolar Geometric Priors

**by Qian Xu, [Qiong Wang](https://homepage.zjut.edu.cn/wq1/), Tiantian Zeng, [Ting Su](https://www.smbu.edu.cn/info/5731/108711.htm), [Yan Li](https://homepage.zjut.edu.cn/yanl/), Huiyu Duan, [Shishun Tian](https://shishuntian.github.io/)* and Guangtao Zhai**

**[[ICIG2026 Paper]](https://link.springer.com/chapter/10.1007/978-981-92-7198-6_50)**

## Abstract

>Light Field Referring Image Segmentation (LF-RIS) aims to segment a target object in a central view of light field guided by a natural language expression. Existing light field methods rely on simplistic view warping or global depth tokens, thereby failing to fully exploit the rich geometrical structures within the light field. In this paper, we propose a structure-aware referring segmentation framework that explicitly injects epipolar geometric priors into a Large Language Model (LLM). Specifically, we decouple physical constraints from Epipolar Plane Image (EPI): an EPI Edge Extractor captures high-frequency boundary cues across sub-aperture views, and an EPI Depth Extractor encodes dense depth cues through a shifted-view cost volume. To bridge the gap between semantic embedding and geometry features, an Edge Semantic Enhancement module aligns semantic embeddings with EPI boundaries. Subsequently, a Depth Semantic Fusion module propagates these features guided by a depth similarity matrix, effectively preventing feature inconsistency across occlusions. Extensive experiments on the Ref-UrbanLF dataset demonstrate that our method significantly outperforms current state-of-the-art methods.



## Network architecture

![icig_frame](imgs/overview8.png)

## Comparison with SOTA metrics

![Evaluation_dehazed](imgs/evaluate.png)

## Setup Environment

In that environment, the requirements can be installed with:

```shell
pip install -r requirements.txt
pip install flash-attn --no-build-isolation
```

All experiments were executed on two NVIDIA GeForce RTX 4090.

### Pre-trained weights

#### LLaVA

To train model, you need to follow the [instruction](https://github.com/haotian-liu/LLaVA/blob/main/docs/MODEL_ZOO.md) to merge the LLaVA delta weights. Typically, we use the final weights `LLaVA-Lightning-7B-v1-1` and `LLaVA-13B-v1-1` merged from `liuhaotian/LLaVA-Lightning-7B-delta-v1-1` and `liuhaotian/LLaVA-13b-delta-v1-1`, respectively. For Llama2, we can directly use the LLaVA full weights `liuhaotian/llava-llama-2-13b-chat-lightning-preview`.

#### SAM ViT-H weights

Download SAM ViT-H pre-trained weights from the [link](https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth).

### Dataset Link

Ref-UrbanLF-Real and Ref-UrbanLF-Syn are publicly available in [Baiduyun](https://pan.baidu.com/s/1-aAifpRd3nF8yasnaH0hvA) (key: fgb3). 


### Training

```
deepspeed  --include localhost:0,1 \
 --master_port=23999 train_ds.py \
  --version="/checkpoint/model-7B-v1" \
  --dataset_dir='/dataset' \
  --vision_pretrained="/sam_vit_h_4b8939.pth" \
  --dataset="refer_seg" \
  --refer_seg_data="ref-urbanlf-syn" \
  --sample_rates="1" \
  --val_dataset="ref-urbanlf-syn|syn|val" \
  --exp_name="xxx" 
```

When training is finished, to get the full model weight:

```
cd ./runs/ckpt_model && python zero_to_fp32.py . ../pytorch_model.bin
```

### Merge LoRA Weight

Merge the LoRA weights of `pytorch_model.bin`, save the resulting model into your desired path in the Hugging Face format:

```
CUDA_VISIBLE_DEVICES="" python merge_lora_weights_and_save_hf_model.py \
  --version="PATH_TO_LLaVA" \
  --weight="PATH_TO_pytorch_model.bin" \
  --save_path="PATH_TO_SAVED_MODEL"
```

For example:

```
CUDA_VISIBLE_DEVICES="0,1" python3 merge_lora_weights_and_save_hf_model.py \
  --version="/checkpoint/model-7B-v1" \
  --weight="/runs/model-7b-syn/pytorch_model.bin" \
  --save_path="/model-7b-syn"
```

### Validation

```
deepspeed --master_port=24999 train_ds.py \
  --version="/checkpoint/model-7B-v1" \
  --dataset_dir='/dataset' \
  --vision_pretrained="./sam_vit_h_4b8939.pth" \
  --exp_name="xxx" \
  --dataset="refer_seg" \
  --val_dataset="ref-urbanlf-syn|syn|val" \
  --eval_only
```



## Citation

If you find this paper useful in your research, please consider citing:

```
@ARTICLE{SALFRIS,
  author={Qian Xu, Qiong Wang, Tiantian Zeng, Ting Su, Yan Li, Huiyu Duan, Shishun Tian and Guangtao Zhai},
  journal={The 14th International Conference on Image and Graphics (ICIG)}, 
  title={Structure-Aware Light Field Referring Image Segmentation via Epipolar Geometric Priors}, 
  year={2027},
  pages={673--685},
  doi={https://doi.org/10.1007/978-981-92-7198-6_50}
```

## Acknowledgements

This paper is based on the following open-source projects. We thank the authors for making the source code publicly available.

* [LFLLM](https://github.com/ShishunTian/LFLLM-TBC2026)
* [LISA](https://github.com/JIA-Lab-research/LISA)
* [UrbanLF](https://github.com/HAWKEYE-Group/UrbanLF)
* [LLaVA](https://github.com/haotian-liu/LLaVA) 
* [SAM](https://github.com/facebookresearch/segment-anything)

