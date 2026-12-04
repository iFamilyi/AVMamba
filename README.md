# AVMamba：Joint Audio-Visual Mamba for Video

<p align="center">
  <img src="./img/architecture.png">
</p>

Existing video hashing methods primarily rely on visual signals only to model video semantics, overlooking synchronized audio signals. Additionally, their network architectures predominantly utilize MLP, CNN, LSTM, or Transformer, with little exploration of the emerging Mamba approach. In this paper, we propose a novel Mamba-based method, dubbed AVMamba, which jointly leverages audio-visual signals to characterize videos. Initially, it vectorizes the audio and visual signals of the input video independently through two pre-trained foundational models: AST and ViT. Subsequently, these signals are fed into two distinct Mamba encoders, resulting in sequential embeddings that correspond to audio segments and visual keyframes. Then, a novel Cross-Mamba block is introduced to facilitate semantic interactions between the spatio-temporal audio-visual representations. Following this, an attention-based fusion module integrates the audio-visual semantics into a unified vector, serving as a latent embedding for the input video. Finally, this embedding is forwarded to a hash layer for the generation of a binary-like hash code. To train this model, we craft six positive-negative sample contrastive patterns based on the audio-visual signals and hierarchical semantic representations of the input videos, integrating them into a comprehensive contrastive loss function. Extensive experiments on two large video datasets, ActivityNet and FCVID, demonstrate that AVMamba not only outperforms state-of-the-art competitors on retrieval metrics, but also requires similar or even less time for model training and inference. Our ablation studies highlight the significance of leveraging audio-visual signals jointly, the proposed Cross-Mamba block, and the tailored contrastive loss function.

## Catalogue

- [Getting Started](#getting-started)
- [Data Processing](#data-processing)
- [Train](#train)
- [Test](#test)
- [Citation](#citation)

## Getting Started

1. Clone this repository:

```
git clone https://AVHash.git
cd AVHash
```

2. Create a conda environment and install the dependencies:

```
conda create -n avhash python=3.10
conda activate avhash
pip install torch==2.1.0 torchvision==0.16.0 torchaudio==2.1.0 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

## Data Processing

1. Download Datasets

   Datasets of FCVID and ActivityNet are provided by the authors of **AVHash**. You can download them from the following links.

   | *Dataset*   | *Link*                                                       |
   | ----------- | ------------------------------------------------------------ |
   | FCVID       | [Link](https://pan.baidu.com/s/1xlViGrhOQ8Jrwgn0UEtukg?pwd=snw3) |
   | ActivityNet | [Link](https://pan.baidu.com/s/1d9B8p-1oVNRy88Xgo5somw?pwd=6ji8) |

2. Feauture Extraction

   2.1 **Video Processing**:

   - For each video, uniformly extract 25 frames.
   - Uniformly divide the audio into 25 segments.

   2.2 **Feature Extraction**:

   - For each frame, use the [CLIP](https://github.com/openai/CLIP) model to generate a 768-dimensional vector.
   - For each audio segment, use the [AST](https://github.com/YuanGongND/ast) model to generate a 768-dimensional vector.

   2.3 **Data Storage**:

   - Each video has `(25, 768)` image features and `(25, 768)` audio features.

   - Store the features of each video in one HDF5 file.

   - Store all audio features in another HDF5 file.

     The structure of the HDF5 file storing video features is as follows:

     ```
     ActivityNet_image.h5
     ├── v_---9CpRcKoU
     │ └── vectors
     │ └── Type: float32
     ├── v_--0edUL8zmA
     │ └── vectors
     │ ├── Shape: (25, 768)
     │ └── Type: float32
     ├── v_--1DO2V4K74
     │ └── vectors
     │ ├── Shape: (25, 768)
     │ └── .....
     └── .....
     ```

     The structure of the HDF5 file storing audio features is as follows:

      ```
     ActivityNet_audio.h5
     ├── v_---9CpRcKoU
     │ └── vectors
     │ └── Type: float32
     ├── v_--0edUL8zmA
     │ └── vectors
     │ ├── Shape: (25, 768)
     │ └── Type: float32
     ├── v_--1DO2V4K74
     │ └── vectors
     │ ├── Shape: (25, 768)
     │ └── .....
     └── .....
      ```

   

     In above structure:

     - Each video's ID serves as the top-level group name.
     - Each group contains a dataset named vectors.
     - The vectors dataset contains the image or audio features of the video, with a shape of (25, 768) and a type of float32.
       

3. Dataset Splitting

   Split the dataset into training, validation, and test sets evenly based on categories. The file IDs for different data splits are stored in `train.txt`, `test.txt`, and `val.txt` files respectively.

   **ActivityNet** contents are as follows, with each line including: videoname, video frame count, category.

   ```
   v_JDg--pjY5gg,3153,10
   v_DFAodsf1dWk,6943,10,10,10
   v_J__1J4MmH4w,3370,10,10,10,10
   ...
   ```

    **FCVID** contents are as follows, with each line including: videoname, category.

   ```
   --0K_j-zexM,76
   --1DKnUmLNQ,163
   --45hTBwKRI,117
   ...
   ```

4. Configure the **Anet.json** and **fcvid.json** file in ./Json/

   ```
   {
   "dataset":  dataset ("actnet" or "fcvid")
   "data_path": path to the image frames floder,
   "num_class":  dataset classes, 200(actnet) or 239(fcivd)
   "train_list": "path to the train set file",
   "val_list": "path to the validation set file",
   "test_list": "path to the test set file",
   "retrieval_list": "path to the databese set (train set) file"
   }
   ```


  ## Train

  To train AVMamba on FCVID:

  ```bash
python run.py --dataset "path to fcvid.json" --hashcode_size 64 --lr le-4 --max_iter 100 --device cuda:0 --batch_size 128 --result_log_dir " " --result_weight_dir " "
  ```

  To train AVMamba on ActivityNet:

  ```bash
python run.py --dataset "path to Anet.json" --hashcode_size 64 --lr le-4 --max_iter 100 --device cuda:0 --batch_size 128 --result_log_dir " " --result_weight_dir " "
  ```

  Options:

  - `--dataset`: path to Anet.json or fcvid.json
  - `--hashcode_size`: code length of hash.
  - `--lr`: learning rate.
  - `--max_iter`: training epochs.
  - `--device`: choose the gpu to use.
  - `--batch_size`: the number of videos in a batch.
  - `--result_log_dir`: path to save log
  - `--result_weight_dir`: path to save weight


  ## Test

  To test AVMamba on FCVID:

  ```bash
python test.py --dataset "path to fcvid.json" --hashcode_size 64 --device cuda:0 --batch_size 128 --weight_path " "
  ```

  To test AVMamba on ActivityNet: 

  ```bash
python test.py --dataset "path to Anet.json" --hashcode_size 64 --device cuda:0 --batch_size 128 --weight_path " "
  ```

  Options:

  - `--dataset`: path to Anet.json or fcvid.json
  - `--hashcode_size`: code length of hash.
  - `--device`: choose the gpu to use.
  - `--weight_path`: the path to the weights to be loaded.
  - `--batch_size`: the number of videos in a batch.
  - `--weight_path`: the path to the weights to be loaded.


 ## Citation

If you find this repository useful, please consider citing our work. This project builds upon the code and datasets released by the authors of **AVHash**; please also cite the AVHash paper.

```bibtex
@inproceedings{zhou2024avhash,
  title     = {AVHash: Joint Audio-Visual Hashing for Video Retrieval},
  author    = {Zhou, Yuxiang and Sun, Zhe and Liu, Rui and Chen, Yong and Zhang, Dell},
  booktitle = {Proceedings of the ACM International Conference on Multimedia (ACM MM)},
  year      = {2024}
}
```

 ## Contact

For questions and further information about this research, please don't hesitate to contact us:

| Name         | Email                    |
| ------------ | ------------------------ |
| Yuxiang Zhou | yuxiang.zhou@bupt.edu.cn |
| Yong Chen    | yong.chen@bupt.edu.cn    |

We welcome collaboration opportunities and are happy to provide additional details about our work.
