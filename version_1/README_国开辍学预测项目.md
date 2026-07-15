# 国家开放大学学生辍学预测项目 README

## 1. 项目目标

本项目用于实现国家开放大学平台的学生辍学预测算法。

输入数据包括：

1. `学生基本信息.csv`：学生静态画像信息；
2. `25秋学生行为统计.csv`：学生在 25 秋学期的学习行为统计；
3. `25秋期末成绩.csv`：学生在 25 秋学期的课程成绩信息；
4. `labels.csv`：学生辍学标签文件，可选。如果标签已经包含在 `学生基本信息.csv` 中，则不需要单独提供。

输出目标：

- 对每个学生预测其是否存在辍学风险；
- 输出二分类结果和辍学概率；
- 按照 8:1:1 划分训练集、验证集、测试集；
- 支持两种算法版本：
  - `lightgbm`：第一阶段，基于 LightGBM 的机器学习模型；
  - `deep`：第二阶段，基于静态特征、行为特征、成绩特征的门控融合神经网络模型；
- 使用命令行参数 `--model_type` 控制运行哪个版本。

运行示例：

```bash
python src/main.py --model_type lightgbm
```

或者：

```bash
python src/main.py --model_type deep
```

---

## 2. 算法设计背景

本项目参考论文《基于学习行为的 MOOC 用户持续学习预测框架》的整体思想。

原论文任务是：

```text
用户信息 + 课程信息 + 用户-课程学习行为 -> 是否退课
```

当前国家开放大学平台任务是：

```text
学生基本信息 + 学生行为统计 + 课程成绩表现 -> 是否辍学
```

两者的区别在于：

- 原论文预测的是“学生是否退掉某一门课程”；
- 当前任务预测的是“学生是否整体辍学、超期清退或主动退学”。

因此，本项目不直接复现原论文，而是参考其核心思想进行适配：

1. 原论文中的“用户信息”对应当前任务中的 `学生基本信息`；
2. 原论文中的“课程信息”对应当前任务中的 `课程成绩表现`；
3. 原论文中的“学习行为”对应当前任务中的 `学生行为统计`；
4. 原论文中的“门控融合”思想对应当前任务中的 `静态-动态特征门控融合`；
5. 最终输出学生级的辍学风险概率。

---

## 3. 项目目录结构

请按照如下结构创建项目：

```text
dropout_prediction/
├── data/
│   ├── raw/
│   │   ├── 学生基本信息.csv
│   │   ├── 25秋学生行为统计.csv
│   │   ├── 25秋期末成绩.csv
│   │   └── labels.csv
│   ├── processed/
│   │   ├── train.csv
│   │   ├── val.csv
│   │   └── test.csv
├── configs/
│   └── default.yaml
├── src/
│   ├── main.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── split_data.py
│   ├── train.py
│   ├── evaluate.py
│   ├── utils.py
│   └── models/
│       ├── lightgbm_model.py
│       └── deep_model.py
├── outputs/
│   ├── models/
│   ├── predictions/
│   ├── logs/
│   └── figures/
├── requirements.txt
└── README.md
```

---

## 4. 数据文件说明

原始数据统一放在：

```text
data/raw/
```

### 4.1 学生基本信息.csv

该文件是一行一个学生，字段可能包括：

```text
分部代码
分部名称
学院代码
学院名称
班级信息
学号
性别
专业名称
学生类别
专业层次
学科门类
出生日期
民族
籍贯
家庭住址
政治面貌
文化程度
毕业学校
毕业专业
原门类
是否辍学
```

说明：

- `学号` 是主键；
- `是否辍学` 是标签字段，如果标签不在该文件中，则需要从 `labels.csv` 中读取；
- `出生日期` 可能是年份，例如 `1998`，也可能是日期格式，需要兼容处理；
- `班级信息` 中可能包含入学年份或入学批次，需要尝试用正则提取；
- `家庭住址`、`毕业学校`、`毕业专业` 等字段可能是高基数字段，需要低频合并。

### 4.2 25秋学生行为统计.csv

该文件是一行一个学生在 25 秋学期的行为统计，字段包括：

```text
学期
学号
在线天数
学生课程行为总数
学生浏览数据
学生提交形考数
学生被评阅形考数
学生发帖总次数
学生回帖总次数
学生被回帖数
学生访问时长
```

说明：

- `学号` 是主键；
- `学期` 可以保留为类别特征；
- 其余字段大多是数值型行为统计；
- 这些字段用于表示学生学习活跃度。

### 4.3 25秋期末成绩.csv

该文件是一行一个学生的一门课程成绩，字段包括：

```text
学期
学号
课程代码
课程名称
成绩
```

说明：

- 一个学生可能对应多行课程成绩；
- 需要按照 `学号` 聚合为学生级成绩特征；
- `成绩` 需要转成数值；
- 如果成绩缺失，需要记录缺失数量和缺失比例。

### 4.4 labels.csv

如果标签单独提供，则格式为：

```text
学号,是否辍学
```

标签定义：

```text
1 = 辍学 / 超期清退 / 主动退学 / 学籍注销
0 = 未辍学 / 正常在籍 / 正常毕业
```

---

## 5. 标签要求

本项目按照有监督二分类任务实现，因此最终建模表中必须存在标签字段。

默认标签字段名：

```text
是否辍学
```

代码需要支持通过参数指定标签字段：

```bash
python src/main.py --label_col 是否辍学
```

代码必须检查最终合并后的数据中是否存在标签字段。

如果没有找到标签字段，需要直接报错：

```text
未找到标签字段：是否辍学。请在 学生基本信息.csv 中添加该字段，或提供 data/raw/labels.csv。
```

标签需要被处理成整数 0/1。

如果存在其他形式的标签，例如：

```text
是 / 否
辍学 / 未辍学
退学 / 正常
清退 / 在籍
```

需要在代码中支持映射为 0/1，或者在报错信息中提示用户手动转换。

缺失标签的样本不能进入训练、验证、测试划分。

---

## 6. 数据处理总流程

整体数据处理流程如下：

```text
读取三份 CSV
        ↓
统一学号字段类型
        ↓
清洗学生基本信息
        ↓
构造学生行为统计特征
        ↓
聚合期末成绩为学生级成绩特征
        ↓
按照学号合并三类特征
        ↓
合并辍学标签
        ↓
检查标签是否存在
        ↓
处理缺失值
        ↓
划分 train / val / test = 8:1:1
        ↓
根据 model_type 选择模型
        ↓
训练模型
        ↓
验证集选择最佳模型
        ↓
测试集评估
        ↓
保存模型、预测结果、评价指标
```

---

## 7. 数据读取要求

在 `src/data_loader.py` 中实现：

```python
def load_csv_auto_encoding(path):
    """
    自动尝试 utf-8-sig、utf-8、gbk、gb18030 读取 CSV。
    返回 pandas.DataFrame。
    """
```

```python
def load_raw_data(data_dir, config):
    """
    读取学生基本信息、学生行为统计、期末成绩、可选标签文件。
    返回：
        student_info_df
        behavior_df
        grade_df
        labels_df
    """
```

要求：

1. 文件名包含中文，需要正确读取；
2. 优先使用 `utf-8-sig`；
3. 如果失败，依次尝试 `utf-8`、`gbk`、`gb18030`；
4. 所有数据中的 `学号` 必须转成字符串；
5. 如果 `labels.csv` 不存在，`labels_df` 返回 `None`；
6. 如果必要文件不存在，需要给出清晰报错。

---

## 8. 特征工程设计

在 `src/feature_engineering.py` 中实现以下函数：

```python
def build_student_features(student_info_df, config):
    pass

def build_behavior_features(behavior_df, config):
    pass

def build_grade_features(grade_df, config):
    pass

def merge_all_features(student_features, behavior_features, grade_features, labels_df, config):
    pass
```

---

## 9. 学生基本信息特征工程

### 9.1 类别特征

来自 `学生基本信息.csv` 的类别字段包括：

```text
分部代码
分部名称
学院代码
学院名称
性别
专业名称
学生类别
专业层次
学科门类
民族
籍贯
家庭住址
政治面貌
文化程度
毕业学校
毕业专业
原门类
班级信息
```

处理要求：

1. 缺失值填充为 `"未知"`；
2. 去掉前后空格；
3. 统一转成字符串；
4. 对高基数字段进行低频合并；
5. 出现次数小于 `min_category_count` 的类别统一替换为 `"其他"`。

高基数字段至少包括：

```text
家庭住址
毕业学校
毕业专业
专业名称
班级信息
```

### 9.2 数值与衍生特征

需要构造：

```text
年龄
入学年份
已学习年限
是否本科
是否专科
```

具体规则：

#### 年龄

从 `出生日期` 中提取年份。

兼容以下格式：

```text
1998
1998.0
1998-01-01
1998/01/01
19980101
```

计算：

```text
年龄 = current_year - 出生年份
```

其中 `current_year` 默认从配置文件读取：

```yaml
current_year: 2025
```

异常年龄需要置为缺失，例如：

```text
年龄 < 15 或 年龄 > 80
```

#### 入学年份

从 `班级信息` 中用正则提取 `20xx` 年份。

例如：

```text
2023秋某专业班 -> 2023
2021春本科班 -> 2021
```

如果无法提取，则置为缺失。

#### 已学习年限

```text
已学习年限 = current_year - 入学年份
```

如果 `入学年份` 缺失，则 `已学习年限` 也置为缺失。

#### 是否本科 / 是否专科

根据 `专业层次` 字段构造：

```text
是否本科 = 1 if 专业层次包含 "本科" else 0
是否专科 = 1 if 专业层次包含 "专科" or "高职" else 0
```

---

## 10. 学生行为统计特征工程

### 10.1 原始行为数值特征

来自 `25秋学生行为统计.csv` 的原始行为特征包括：

```text
在线天数
学生课程行为总数
学生浏览数据
学生提交形考数
学生被评阅形考数
学生发帖总次数
学生回帖总次数
学生被回帖数
学生访问时长
```

处理要求：

1. 转成数值；
2. 非法值转为缺失；
3. 缺失值先保留，合并后再统一填充；
4. 负数需要置为缺失或 0；
5. 计数类特征后续需要支持 `log1p`。

### 10.2 行为衍生特征

需要构造：

```text
平均每日访问时长
平均每日行为数
浏览占比
形考提交占比
形考评阅占比
论坛互动总数
论坛互动占比
是否零在线
是否零行为
是否零访问时长
是否未提交形考
```

计算公式：

```text
平均每日访问时长 = 学生访问时长 / (在线天数 + 1)
平均每日行为数 = 学生课程行为总数 / (在线天数 + 1)
浏览占比 = 学生浏览数据 / (学生课程行为总数 + 1)
形考提交占比 = 学生提交形考数 / (学生课程行为总数 + 1)
形考评阅占比 = 学生被评阅形考数 / (学生提交形考数 + 1)
论坛互动总数 = 学生发帖总次数 + 学生回帖总次数 + 学生被回帖数
论坛互动占比 = 论坛互动总数 / (学生课程行为总数 + 1)
是否零在线 = 1 if 在线天数 == 0 else 0
是否零行为 = 1 if 学生课程行为总数 == 0 else 0
是否零访问时长 = 1 if 学生访问时长 == 0 else 0
是否未提交形考 = 1 if 学生提交形考数 == 0 else 0
```

### 10.3 log1p 变换

对明显偏态的计数特征增加 `log1p` 版本。

建议生成新字段，不覆盖原始字段。

例如：

```text
log1p_学生课程行为总数
log1p_学生浏览数据
log1p_学生提交形考数
log1p_学生被评阅形考数
log1p_学生发帖总次数
log1p_学生回帖总次数
log1p_学生被回帖数
log1p_学生访问时长
log1p_论坛互动总数
log1p_平均每日访问时长
log1p_平均每日行为数
```

---

## 11. 期末成绩特征工程

`25秋期末成绩.csv` 是课程级数据，需要按 `学号` 聚合成学生级特征。

### 11.1 成绩清洗

要求：

1. `成绩` 转为数值；
2. 非法值转为缺失；
3. 成绩小于 0 或大于 100 的值置为缺失；
4. 保留成绩缺失数量；
5. 一个学生多门课程需要一起聚合。

### 11.2 成绩聚合特征

按照 `学号` 构造以下特征：

```text
修读课程数
平均成绩
最高成绩
最低成绩
成绩标准差
成绩中位数
及格课程数
不及格课程数
及格率
不及格率
零分课程数
零分比例
高分课程数
高分比例
成绩缺失课程数
成绩缺失比例
是否存在零分
是否全部不及格
是否全部及格
是否无成绩记录
```

定义：

```text
及格 = 成绩 >= 60
不及格 = 成绩 < 60
零分 = 成绩 == 0
高分 = 成绩 >= 85
```

计算公式：

```text
修读课程数 = 当前学生的课程记录数
平均成绩 = 非缺失成绩均值
最高成绩 = 非缺失成绩最大值
最低成绩 = 非缺失成绩最小值
成绩标准差 = 非缺失成绩标准差
成绩中位数 = 非缺失成绩中位数
及格课程数 = 成绩 >= 60 的课程数
不及格课程数 = 成绩 < 60 的课程数
及格率 = 及格课程数 / 有效成绩课程数
不及格率 = 不及格课程数 / 有效成绩课程数
零分课程数 = 成绩 == 0 的课程数
零分比例 = 零分课程数 / 有效成绩课程数
高分课程数 = 成绩 >= 85 的课程数
高分比例 = 高分课程数 / 有效成绩课程数
成绩缺失课程数 = 成绩缺失的课程数
成绩缺失比例 = 成绩缺失课程数 / 修读课程数
是否存在零分 = 1 if 零分课程数 > 0 else 0
是否全部不及格 = 1 if 有效成绩课程数 > 0 and 不及格课程数 == 有效成绩课程数 else 0
是否全部及格 = 1 if 有效成绩课程数 > 0 and 及格课程数 == 有效成绩课程数 else 0
```

如果某个学生没有任何成绩记录，则：

```text
是否无成绩记录 = 1
其他成绩聚合特征填充为 0
```

否则：

```text
是否无成绩记录 = 0
```

---

## 12. 三类数据合并

以 `学生基本信息.csv` 为主表，按照 `学号` 左连接行为特征和成绩特征。

合并逻辑：

```python
df = student_features.merge(behavior_features, on="学号", how="left")
df = df.merge(grade_features, on="学号", how="left")

if labels_df is not None:
    df = df.merge(labels_df, on="学号", how="left")
```

合并要求：

1. `学号` 必须全部转成字符串；
2. 行为缺失表示没有行为记录，对行为数值特征填充为 0；
3. 成绩缺失表示没有成绩记录，对成绩数值特征填充为 0，并设置 `是否无成绩记录 = 1`；
4. 标签缺失的样本删除并打印数量；
5. 合并后保存完整建模表：

```text
data/processed/full_features.csv
```

---

## 13. 数据集划分

在 `src/split_data.py` 中实现：

```python
def split_train_val_test(df, label_col, seed=42):
    pass
```

划分比例：

```text
train : val : test = 8 : 1 : 1
```

要求：

1. 使用固定随机种子；
2. 按照标签分层抽样；
3. 先划分 test 10%；
4. 再从剩余 90% 中划分 val，使最终比例约为 8:1:1；
5. 保存到：

```text
data/processed/train.csv
data/processed/val.csv
data/processed/test.csv
```

推荐实现：

```python
train_val, test = train_test_split(
    df,
    test_size=0.1,
    stratify=df[label_col],
    random_state=seed
)

train, val = train_test_split(
    train_val,
    test_size=1/9,
    stratify=train_val[label_col],
    random_state=seed
)
```

如果某一类样本数量过少，导致分层抽样失败，需要报错并提示标签分布问题。

---

## 14. 第一阶段模型：LightGBM

### 14.1 目标

实现基于 LightGBM 的学生辍学二分类模型。

运行命令：

```bash
python src/main.py --model_type lightgbm
```

### 14.2 预处理

在 `src/preprocessing.py` 中实现 `LightGBMPreprocessor`。

要求：

```python
class LightGBMPreprocessor:
    def fit_transform(self, train_df):
        pass

    def transform(self, df):
        pass
```

处理逻辑：

1. 删除 `学号` 和标签字段；
2. 自动识别类别特征和数值特征；
3. 类别特征缺失填充为 `"未知"`；
4. 数值特征缺失用训练集中位数填充；
5. 类别特征使用 `OrdinalEncoder`；
6. 未见过类别使用 `unknown_value=-1`；
7. 所有 imputer 和 encoder 只能在训练集 fit；
8. 验证集和测试集只能 transform。

### 14.3 LightGBM 参数

默认参数：

```python
params = {
    "objective": "binary",
    "metric": ["auc", "binary_logloss"],
    "boosting_type": "gbdt",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": -1,
    "min_child_samples": 20,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_alpha": 0.0,
    "reg_lambda": 1.0,
    "n_estimators": 2000,
    "random_state": 42,
    "class_weight": "balanced"
}
```

使用验证集进行 early stopping：

```text
early_stopping_rounds = 100
```

### 14.4 LightGBM 输出

训练完成后输出：

```text
outputs/models/lightgbm_model.pkl
outputs/models/lightgbm_preprocessor.pkl
outputs/predictions/lightgbm_val_predictions.csv
outputs/predictions/lightgbm_test_predictions.csv
outputs/figures/lightgbm_feature_importance.csv
outputs/figures/lightgbm_feature_importance_top30.png
outputs/logs/lightgbm_metrics.json
```

预测文件字段：

```text
学号
是否辍学
pred_prob
pred_label
```

`pred_prob` 是模型预测为辍学的概率。

`pred_label` 使用阈值 0.5：

```text
pred_label = 1 if pred_prob >= 0.5 else 0
```

---

## 15. 第二阶段模型：门控融合神经网络

### 15.1 目标

实现一个静态-动态门控融合神经网络，参考论文中的“上下文感知 + 门控融合”思想。

运行命令：

```bash
python src/main.py --model_type deep
```

整体结构：

```text
学生静态特征编码器
        ↓
学生行为特征编码器
        ↓
学生成绩特征编码器
        ↓
门控融合层
        ↓
MLP 分类器
        ↓
辍学概率
```

---

### 15.2 特征分组

深度模型需要显式划分三组特征。

#### A. static_features

来自学生基本信息：

```text
分部代码
分部名称
学院代码
学院名称
性别
专业名称
学生类别
专业层次
学科门类
民族
籍贯
政治面貌
文化程度
毕业学校
毕业专业
原门类
班级信息
年龄
入学年份
已学习年限
是否本科
是否专科
```

其中类别字段使用 embedding，数值字段直接标准化后输入。

#### B. behavior_features

来自行为统计及衍生特征：

```text
在线天数
学生课程行为总数
学生浏览数据
学生提交形考数
学生被评阅形考数
学生发帖总次数
学生回帖总次数
学生被回帖数
学生访问时长
平均每日访问时长
平均每日行为数
浏览占比
形考提交占比
形考评阅占比
论坛互动总数
论坛互动占比
是否零在线
是否零行为
是否零访问时长
是否未提交形考
log1p_学生课程行为总数
log1p_学生浏览数据
log1p_学生提交形考数
log1p_学生被评阅形考数
log1p_学生发帖总次数
log1p_学生回帖总次数
log1p_学生被回帖数
log1p_学生访问时长
log1p_论坛互动总数
log1p_平均每日访问时长
log1p_平均每日行为数
```

#### C. grade_features

来自成绩聚合：

```text
修读课程数
平均成绩
最高成绩
最低成绩
成绩标准差
成绩中位数
及格课程数
不及格课程数
及格率
不及格率
零分课程数
零分比例
高分课程数
高分比例
成绩缺失课程数
成绩缺失比例
是否存在零分
是否全部不及格
是否全部及格
是否无成绩记录
```

---

### 15.3 深度模型预处理

在 `src/preprocessing.py` 中实现 `DeepPreprocessor`。

要求：

```python
class DeepPreprocessor:
    def fit_transform(self, train_df):
        pass

    def transform(self, df):
        pass
```

处理逻辑：

1. 类别特征使用 vocab 映射为 index；
2. 每个类别字段建立独立 vocab；
3. 缺失类别映射为 `<NA>`；
4. 未见类别映射为 `<UNK>`；
5. 数值特征缺失用训练集中位数填充；
6. 数值特征使用 `StandardScaler`；
7. scaler、vocab、imputer 只能在训练集 fit；
8. 验证集和测试集只能 transform；
9. 保存预处理器到：

```text
outputs/models/deep_preprocessor.pkl
```

返回给 Dataset 的数据格式：

```python
{
    "static_cat": ...,
    "static_num": ...,
    "behavior_num": ...,
    "grade_num": ...,
    "label": ...,
    "id": ...
}
```

---

### 15.4 Dataset

在 `src/models/deep_model.py` 中实现：

```python
class DropoutDataset(torch.utils.data.Dataset):
    def __init__(self, processed_data):
        pass

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass
```

返回：

```python
{
    "static_cat": torch.LongTensor,
    "static_num": torch.FloatTensor,
    "behavior_num": torch.FloatTensor,
    "grade_num": torch.FloatTensor,
    "label": torch.FloatTensor,
    "id": str
}
```

---

### 15.5 StaticEncoder

静态特征包含类别特征和数值特征。

类别特征使用 embedding。

建议 embedding 维度统一为：

```text
embedding_dim = 16
```

实现：

```python
class StaticEncoder(nn.Module):
    def __init__(self, cat_cardinalities, num_static_num_features, embedding_dim, hidden_dim, dropout):
        pass

    def forward(self, static_cat, static_num):
        pass
```

结构：

```text
每个类别字段 Embedding
        ↓
拼接所有类别 embedding
        ↓
拼接静态数值特征
        ↓
Linear
BatchNorm
ReLU
Dropout
Linear
ReLU
        ↓
static_repr
```

输出维度：

```text
hidden_dim = 128
```

---

### 15.6 BehaviorEncoder

行为特征全部是数值特征。

实现：

```python
class BehaviorEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        pass

    def forward(self, behavior_num):
        pass
```

结构：

```text
Linear(input_dim, 128)
BatchNorm
ReLU
Dropout
Linear(128, hidden_dim)
ReLU
```

输出：

```text
behavior_repr
```

---

### 15.7 GradeEncoder

成绩特征全部是数值特征。

实现：

```python
class GradeEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        pass

    def forward(self, grade_num):
        pass
```

结构：

```text
Linear(input_dim, 128)
BatchNorm
ReLU
Dropout
Linear(128, hidden_dim)
ReLU
```

输出：

```text
grade_repr
```

---

### 15.8 GatedFusionModel

实现门控融合模型：

```python
class GatedFusionModel(nn.Module):
    def __init__(
        self,
        cat_cardinalities,
        num_static_num_features,
        num_behavior_features,
        num_grade_features,
        embedding_dim=16,
        hidden_dim=128,
        dropout=0.2
    ):
        pass

    def forward(self, batch):
        pass
```

forward 逻辑：

```python
static_repr = self.static_encoder(batch["static_cat"], batch["static_num"])
behavior_repr = self.behavior_encoder(batch["behavior_num"])
grade_repr = self.grade_encoder(batch["grade_num"])

fusion_input = torch.cat([static_repr, behavior_repr, grade_repr], dim=-1)

gate_behavior = torch.sigmoid(self.gate_behavior(fusion_input))
gate_grade = torch.sigmoid(self.gate_grade(fusion_input))

fused_behavior = gate_behavior * behavior_repr
fused_grade = gate_grade * grade_repr

final_repr = torch.cat([static_repr, fused_behavior, fused_grade], dim=-1)

logits = self.classifier(final_repr).squeeze(-1)
```

注意：

1. 模型 forward 输出 logits；
2. 不要在模型内部对 logits 做 sigmoid；
3. 训练时使用 `BCEWithLogitsLoss`；
4. 预测时再使用 `torch.sigmoid(logits)` 得到概率；
5. forward 可以额外返回 gate 值，用于解释：

```python
return logits, {
    "gate_behavior": gate_behavior,
    "gate_grade": gate_grade
}
```

分类器结构：

```text
Linear(hidden_dim * 3, hidden_dim)
ReLU
Dropout
Linear(hidden_dim, 1)
```

---

## 16. 深度模型训练

在 `src/train.py` 中实现深度模型训练逻辑。

### 16.1 训练参数

默认参数：

```yaml
deep:
  hidden_dim: 128
  embedding_dim: 16
  dropout: 0.2
  batch_size: 256
  learning_rate: 0.001
  weight_decay: 0.0001
  max_epochs: 100
  early_stopping_patience: 10
  threshold: 0.5
```

### 16.2 损失函数

使用：

```python
torch.nn.BCEWithLogitsLoss
```

如果类别不平衡，使用 `pos_weight`：

```python
pos_weight = num_negative / num_positive
criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], device=device))
```

### 16.3 优化器

使用：

```python
torch.optim.AdamW
```

### 16.4 早停

以验证集 AUC 作为早停指标。

如果验证集 AUC 连续 `early_stopping_patience` 个 epoch 没有提升，则停止训练。

保存验证集 AUC 最好的模型到：

```text
outputs/models/deep_model.pt
```

### 16.5 训练日志

每个 epoch 记录：

```text
epoch
train_loss
val_loss
val_accuracy
val_precision
val_recall
val_f1
val_roc_auc
val_pr_auc
```

保存到：

```text
outputs/logs/deep_training_log.csv
```

---

## 17. 统一训练入口

在 `src/train.py` 中实现：

```python
def run_training(model_type, config, args):
    if model_type == "lightgbm":
        run_lightgbm_pipeline(config, args)
    elif model_type == "deep":
        run_deep_pipeline(config, args)
    else:
        raise ValueError(f"Unsupported model_type: {model_type}")
```

---

## 18. 评价指标

在 `src/evaluate.py` 中实现：

```python
def compute_metrics(y_true, y_prob, threshold=0.5):
    pass

def save_predictions(ids, y_true, y_prob, output_path, threshold=0.5):
    pass
```

需要计算：

```text
Accuracy
Precision
Recall
F1
ROC-AUC
PR-AUC
Confusion Matrix
```

建议额外输出：

```text
辍学类精确率 Precision_1
辍学类召回率 Recall_1
```

注意：

1. `precision_score`、`recall_score`、`f1_score` 需要设置 `zero_division=0`；
2. 如果验证集或测试集中只有一个类别，`roc_auc_score` 会报错，需要 try-except；
3. `average_precision_score` 同样需要 try-except；
4. 混淆矩阵保存为 list 格式，方便写入 JSON。

输出 JSON 示例：

```json
{
  "model_type": "lightgbm",
  "val": {
    "accuracy": 0.85,
    "precision": 0.72,
    "recall": 0.68,
    "f1": 0.70,
    "roc_auc": 0.88,
    "pr_auc": 0.74,
    "confusion_matrix": [[800, 50], [100, 120]]
  },
  "test": {
    "accuracy": 0.84,
    "precision": 0.70,
    "recall": 0.66,
    "f1": 0.68,
    "roc_auc": 0.87,
    "pr_auc": 0.72,
    "confusion_matrix": [[790, 60], [110, 115]]
  }
}
```

---

## 19. main.py 命令行参数

`src/main.py` 需要支持：

```bash
python src/main.py \
  --model_type lightgbm \
  --config configs/default.yaml \
  --data_dir data/raw \
  --output_dir outputs \
  --label_col 是否辍学 \
  --seed 42 \
  --threshold 0.5
```

参数说明：

```text
--model_type: 模型类型，可选 lightgbm / deep
--config: 配置文件路径，默认 configs/default.yaml
--data_dir: 原始数据目录，默认 data/raw
--output_dir: 输出目录，默认 outputs
--label_col: 标签字段名，默认 是否辍学
--seed: 随机种子，默认 42
--threshold: 分类阈值，默认 0.5
```

---

## 20. default.yaml 配置文件

请创建 `configs/default.yaml`：

```yaml
data:
  student_info_file: "学生基本信息.csv"
  behavior_file: "25秋学生行为统计.csv"
  grade_file: "25秋期末成绩.csv"
  label_file: "labels.csv"
  id_col: "学号"
  label_col: "是否辍学"

split:
  train_ratio: 0.8
  val_ratio: 0.1
  test_ratio: 0.1
  seed: 42
  stratify: true

preprocessing:
  min_category_count: 5
  use_log1p: true
  current_year: 2025

lightgbm:
  learning_rate: 0.03
  num_leaves: 31
  max_depth: -1
  min_child_samples: 20
  subsample: 0.8
  colsample_bytree: 0.8
  reg_alpha: 0.0
  reg_lambda: 1.0
  n_estimators: 2000
  early_stopping_rounds: 100
  class_weight: "balanced"

deep:
  hidden_dim: 128
  embedding_dim: 16
  dropout: 0.2
  batch_size: 256
  learning_rate: 0.001
  weight_decay: 0.0001
  max_epochs: 100
  early_stopping_patience: 10
  threshold: 0.5
```

---

## 21. requirements.txt

请创建 `requirements.txt`：

```text
pandas
numpy
scikit-learn
lightgbm
torch
pyyaml
joblib
tqdm
matplotlib
```

可选：

```text
seaborn
```

---

## 22. 输出文件要求

### 22.1 LightGBM 输出

```text
outputs/models/lightgbm_model.pkl
outputs/models/lightgbm_preprocessor.pkl
outputs/predictions/lightgbm_val_predictions.csv
outputs/predictions/lightgbm_test_predictions.csv
outputs/figures/lightgbm_feature_importance.csv
outputs/figures/lightgbm_feature_importance_top30.png
outputs/logs/lightgbm_metrics.json
```

### 22.2 Deep 模型输出

```text
outputs/models/deep_model.pt
outputs/models/deep_preprocessor.pkl
outputs/predictions/deep_val_predictions.csv
outputs/predictions/deep_test_predictions.csv
outputs/logs/deep_metrics.json
outputs/logs/deep_training_log.csv
outputs/logs/deep_gate_statistics.json
```

---

## 23. 预测文件格式

预测结果保存为 CSV。

字段：

```text
学号
是否辍学
pred_prob
pred_label
```

示例：

```csv
学号,是否辍学,pred_prob,pred_label
2036940863796,0,0.1234,0
2089682156019,1,0.8231,1
2242894912845,0,0.3422,0
```

---

## 24. 可解释性要求

### 24.1 LightGBM 特征重要性

输出：

```text
outputs/figures/lightgbm_feature_importance.csv
```

字段：

```text
feature
importance
```

按照 importance 降序排列。

同时输出前 30 个重要特征的图：

```text
outputs/figures/lightgbm_feature_importance_top30.png
```

### 24.2 深度模型门控统计

深度模型需要统计测试集中行为门控和成绩门控的均值。

输出：

```text
outputs/logs/deep_gate_statistics.json
```

示例：

```json
{
  "mean_behavior_gate": 0.62,
  "mean_grade_gate": 0.48
}
```

如果 gate 是向量，则同时保存整体均值：

```json
{
  "mean_behavior_gate": 0.62,
  "mean_grade_gate": 0.48,
  "mean_behavior_gate_per_dim": [...],
  "mean_grade_gate_per_dim": [...]
}
```

---

## 25. 运行示例

### 25.1 训练 LightGBM

```bash
python src/main.py \
  --model_type lightgbm \
  --config configs/default.yaml \
  --data_dir data/raw \
  --output_dir outputs \
  --label_col 是否辍学 \
  --seed 42
```

### 25.2 训练门控融合神经网络

```bash
python src/main.py \
  --model_type deep \
  --config configs/default.yaml \
  --data_dir data/raw \
  --output_dir outputs \
  --label_col 是否辍学 \
  --seed 42
```

---

## 26. 代码健壮性要求

请特别注意以下问题：

1. 所有文件名包含中文，读取文件时必须处理编码问题；
2. `学号` 不要当作数字处理，必须转成字符串；
3. 合并数据时不能因为学号类型不同导致合并失败；
4. 标签必须能被处理成 0/1；
5. 缺失标签的样本不能进入训练；
6. 训练集、验证集、测试集必须按照标签分层抽样；
7. 所有预处理器只能在训练集 fit；
8. 验证集和测试集不能参与特征归一化、类别词表构建和缺失值统计；
9. 如果某些类别在验证集或测试集中没有在训练集中出现，需要映射到 `<UNK>` 或 `-1`；
10. 如果某个学生没有行为记录或成绩记录，需要保留该学生，并用 0 填充对应特征；
11. 输出目录不存在时自动创建；
12. 所有关键步骤需要打印日志；
13. 所有随机种子需要固定；
14. 模型训练完成后需要保存模型、预处理器、预测结果和指标文件；
15. 如果数据规模较小，需要避免深度模型过拟合，使用 dropout、weight decay 和 early stopping。

---

## 27. 最终验收标准

项目完成后，应能执行：

```bash
python src/main.py --model_type lightgbm
```

并成功输出：

```text
outputs/models/lightgbm_model.pkl
outputs/predictions/lightgbm_test_predictions.csv
outputs/logs/lightgbm_metrics.json
```

也应能执行：

```bash
python src/main.py --model_type deep
```

并成功输出：

```text
outputs/models/deep_model.pt
outputs/predictions/deep_test_predictions.csv
outputs/logs/deep_metrics.json
```

最终项目至少需要实现：

1. 自动读取三份 CSV；
2. 自动读取可选标签文件；
3. 自动合并学生静态信息、行为统计、成绩聚合特征；
4. 自动划分训练集、验证集、测试集；
5. 支持 LightGBM 模型；
6. 支持门控融合神经网络模型；
7. 支持通过 `--model_type` 参数切换模型；
8. 输出验证集和测试集预测结果；
9. 输出完整评价指标；
10. 保存模型和预处理器；
11. 输出 LightGBM 特征重要性；
12. 输出深度模型门控统计；
13. 代码结构清晰，方便后续扩展多学期数据。

---

## 28. 当前版本不需要实现的内容

当前项目只需要实现第一阶段和第二阶段，不需要实现：

1. 多学期 LSTM / GRU / Transformer 时间序列模型；
2. PDF 自动解析；
3. 在线部署服务；
4. Web 前端；
5. 数据库读写；
6. 自动干预策略推荐；
7. 复杂因果分析；
8. 复杂可解释性方法，例如 SHAP。

PDF 只作为算法设计参考，不作为模型训练输入。

---

## 29. 重要提醒

当前项目默认已经有真实辍学标签。

如果没有真实辍学标签，不能训练真正的监督式辍学预测模型。此时只能做无监督风险评分或代理标签建模。

本项目请按照“有真实辍学标签”的情况实现。
