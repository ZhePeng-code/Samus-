# US30K 数据集格式说明（示例）

本目录不是真实数据划分，只是**格式示例**。每个 `train.txt` / `val.txt` / `test.txt` 只有几行，
用来展示 `utils/data_us.py` 期望的目录结构与每行写法。真实 US30K 划分在
`dataset/SAMUS/MainPatient/`（train 22,005 / val 6,945 / test 4,370 行）。

## 1. 目录结构

```
US30K/
├── MainPatient/                     # 全局元信息与划分
│   ├── class.json                   # 子目录名 -> 类别数（含背景）
│   ├── train.txt                    # 训练划分（全局）
│   ├── val.txt                      # 验证划分（全局）
│   ├── test.txt                     # 测试划分（全局）
│   ├── train-<Dataset>.txt          # 单个数据集/单个类别的训练划分
│   ├── val-<Dataset>.txt
│   └── test-<Dataset>.txt
└── <Dataset>/                       # 每个数据集一个子目录，例如 Breast-BUSI
    ├── img/<name>.png               # 原图
    ├── label/<name>.png             # 掩膜，与 img 同名
    └── MainPatient/
        ├── train.txt                # 可选：数据集内部划分（当前 loader 不接受，见第 6 节）
        ├── val.txt
        └── test.txt
```

`utils/data_us.py` 实际读取的路径是：

```text
<dataset_path>/MainPatient/<split>.txt          # split 由 config 的 train_split/val_split/test_split 指定
<dataset_path>/<sub_path>/img/<filename>.png
<dataset_path>/<sub_path>/label/<filename>.png
```

`<dataset_path>` 对应 `utils/config.py` 里的 `data_path`；`<split>` 不带 `.txt`，
所以 `test_split = "test"` 读的是 `MainPatient/test.txt`。

## 2. 每行格式

划分文件每行不带 `.png` 后缀，格式由 [data_us.py](../../../utils/data_us.py) 的 `__getitem__` 解析：
文件名里只要含 `test`（如 `test`、`test-CAMUS-demo`）就走测试分支，其余走训练/验证分支。

| 分支 | 行格式 | 示例 | 解析结果 |
|---|---|---|---|
| train / val | `class_id/sub_path/filename`（必须 3 段） | `1/Breast-BUSI/benign0046` | class=1，读取 `Breast-BUSI/img/benign0046.png` |
| test（3 段） | `class_id/sub_path/filename` | `1/Echocardiography-CAMUS/0027_2CH_000` | class 由该行第一段决定 |
| test（2 段） | `sub_path/filename` | `Breast-BUSI/benign0031` | class 取构造 `ImageToImage2D(..., class_id=1)` 的默认值，通常是 1 |
| test（1 段） | `filename` | `benign0001` | **不支持**，会因 `parts[1]` 越界报 `IndexError` |

要点：

- `class_id` 同时决定“用哪个前景类做提示和掩膜”。训练/验证里写错第一列，会静默训练/评测到错误的结构。
- `filename` 不能包含 `/`，否则会被当成更多层级。
- 同一个样本若要参与多类别训练，就按类别重复多行（CAMUS 的做法），见第 4 节。

## 3. class.json

```json
{
    "Breast-BUSI": 2,
    "Echocardiography-CAMUS": 4
}
```

- key 是 `sub_path`（数据集子目录名），value 是**含背景**的类别数。
- 值必须是数字，`utils/data_us.py` 会直接与 `2` 比较。
- 当值为 `2` 时，加载器执行 `mask[mask > 1] = 1`，因此 label PNG 里 0/255、0/1、甚至带抗锯齿的
  2–255 都会被归一化成 0/1。
- 当值大于 `2`（目前只有 CAMUS=4）时不做二值化，label 原值 0/1/2/3 保留。
- 可以额外添加以 `_` 开头的说明字段（如 `_comment`、`_label_names`），不影响读取；
  但不要把数字改成对象，否则加载器取到的就不是类别数了。

## 4. CAMUS 多类别示例

CAMUS 一张图有 3 个前景结构，所以同一文件名会按类别重复出现：

```text
1/Echocardiography-CAMUS/0055_2CH_000   # LV  左心室腔
2/Echocardiography-CAMUS/0055_2CH_000   # MYO 左心室心肌
3/Echocardiography-CAMUS/0055_2CH_000   # LA  左心房
```

对应的单类别划分文件（`train-EchocardiographyLV-CAMUS.txt` 等）只保留一行，用于分结构评测。

注意：如果测试划分只写 2 段（如 `Echocardiography-CAMUS/0027_2CH_000`），class 会回退到默认值 1，
只能评测 LV。要逐类评测，测试划分也必须写成带第一列 class 的 3 段格式
（真实数据里的 `test-CAMUS-demo.txt` 就是这种写法）。

## 5. 新建自己的数据集（检查清单）

1. 建目录：`<data_path>/YourDataset/img/` 和 `<data_path>/YourDataset/label/`，图像与掩膜同名。
2. 在 `<data_path>/MainPatient/class.json` 增加 `"YourDataset": 2`（或实际类别数）。
3. 写划分：
   - `train.txt`、`val.txt`：`1/YourDataset/<name>`
   - `test.txt`：`YourDataset/<name>`（单类默认 class=1）或 `1/YourDataset/<name>`
4. 在 `utils/config.py` 里把 `data_path` 指向包含 `YourDataset/` 和 `MainPatient/` 的目录，
   并核对 `train_split` / `val_split` / `test_split`。
5. 先跑 `python test.py --modelname SAMUS --task <task>` 验证数据能被正常读取。

## 6. 本示例中已知的不一致（仅作格式参考，不要照抄名字）

- `train-ThyroidGland-TG3K.txt`、`val-ThyroidGland-TG3K.txt` 以及 `val.txt` 里的
  `1/ThyroidGland-TG3K/trainval3226` 使用了不存在的目录名；真实目录是 `ThyroidNodule-TG3K`。
- 各数据集子目录下的 `MainPatient/train.txt` / `val.txt` / `test.txt` 只有裸文件名（1 段），
  当前 `ImageToImage2D` 不接受这种格式，保留它们仅用于展示“数据集内部也放一份划分”的结构。

## 7. 相关代码

- 划分解析、路径拼接、class.json 读取：`utils/data_us.py` 的 `ImageToImage2D.__init__` 与 `__getitem__`
- 二值化与 `class_id` 过滤：`utils/data_us.py`
- 提示生成：`utils/data_us.py` 的 `random_click` / `fixed_click`，`utils/generate_prompts.py` 的 `get_click_prompt`
- 任务配置：`utils/config.py` 的 `Config_US30K`
