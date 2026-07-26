# 国家开放大学学生辍学预测项目 README（五类新增数据更新版）

## 1. 项目目标

本项目用于实现国家开放大学平台的学生辍学预测算法。

上一版项目仅使用三类数据：

```text
学生基本信息.csv
25秋期末成绩.csv
25秋学生行为统计.csv
```

当前版本新增五类数据：

```text
学分相关数据.csv
转学转专业相关数据.csv
直播相关数据.csv
各分部开设课程及学分.csv
违纪相关.csv
```

因此，本项目需要在原有“学生侧静态特征 + 交互侧动态特征 + 门控融合预测”的基础上，扩展新的数据读取、特征工程和融合方式。

最终目标仍然是：

```text
针对每个学生，预测其是否会辍学 / 超期清退 / 主动退学。
```

输出：

```text
pred_prob: 学生发生辍学风险的概率
pred_label: 根据阈值得到的二分类预测结果
```

---

## 2. 更新后的数据分类

当前全部数据可以分成三类。

### 2.1 课程侧信息

课程侧信息只有一个文件：

```text
各分部开设课程及学分.csv
```

字段为：

```text
单位代码
课程代码
课程名称
学分
课程类型
课程性质
考试单位
```

课程侧信息不直接作为学生样本输入，而是作为交互侧数据的补充信息。

主要作用：

1. 给 `25秋期末成绩.csv` 中的课程补充学分、课程类型、课程性质、考试单位；
2. 给 `直播相关数据.csv` 中的课程补充学分、课程类型、课程性质、考试单位；
3. 构造学分加权成绩、通过学分、未通过学分、直播覆盖学分等高阶交互特征。

---

### 2.2 学生侧信息

学生侧信息用于构造学生静态画像，包括四个文件：

```text
学生基本信息.csv
学分相关数据.csv
转学转专业相关数据.csv
违纪相关.csv
```

其中：

1. `学生基本信息.csv` 是基础画像，包含地域、专业、层次、文化程度、出生日期等信息；
2. `学分相关数据.csv` 是高阶学习进度信息，反映学生整体毕业进度；
3. `转学转专业相关数据.csv` 是高阶学籍路径变动信息；
4. `违纪相关.csv` 是学生侧风险信息，记录学生违纪次数。

这些文件共同构成学生侧静态特征。

---

### 2.3 交互侧信息

交互侧信息具有较强时效性，用于描述学生在当前学期的学习行为与学习表现，包括三个文件：

```text
25秋期末成绩.csv
25秋学生行为统计.csv
直播相关数据.csv
```

其中：

1. `25秋期末成绩.csv` 是学生-课程-成绩数据；
2. `25秋学生行为统计.csv` 是学生整体学习行为统计数据；
3. `直播相关数据.csv` 是学生-课程-直播学习数据。

交互侧信息需要按 `学号` 聚合为学生级动态特征。

---

## 3. 更新后的算法思路

整体思路保持上一版不变：

```text
学生侧静态特征 + 交互侧动态特征 -> 门控融合 -> 辍学预测
```

更新后的建模方式为：

```text
学生基本信息
学分相关数据
转学转专业数据
违纪相关数据
        ↓
学生侧静态特征编码器
        ↓
student_repr

25秋学生行为统计
25秋期末成绩 + 课程侧信息
直播相关数据 + 课程侧信息
        ↓
交互侧动态特征编码器
        ↓
dynamic_repr

student_repr + dynamic_repr
        ↓
门控融合层
        ↓
fused_repr
        ↓
分类器
        ↓
是否辍学 / 辍学概率
```

说明：

1. 学分相关数据虽然主观上可能是强特征，但不要人为设置更高权重；
2. 学分特征作为学生侧静态画像的一部分，由模型在训练中自适应学习其重要性；
3. 课程侧信息不单独建模，而是用于增强成绩和直播这两类交互数据；
4. 最终仍然使用 LightGBM 和 deep 门控融合模型两个版本；
5. `--model_type lightgbm` 运行 LightGBM 版本；
6. `--model_type deep` 运行门控融合神经网络版本。

---

## 4. 项目目录结构

请保持如下项目结构：

```text
dropout_prediction/
├── data/
│   ├── raw/
│   │   ├── 学生基本信息.csv
│   │   ├── 25秋学生行为统计.csv
│   │   ├── 25秋期末成绩.csv
│   │   ├── 学分相关数据.csv
│   │   ├── 转学转专业相关数据.csv
│   │   ├── 直播相关数据.csv
│   │   ├── 各分部开设课程及学分.csv
│   │   ├── 违纪相关.csv
│   │   └── labels.csv
│   ├── processed/
│   │   ├── full_features.csv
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

## 5. 输入数据字段

### 5.1 学生基本信息.csv

字段为：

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
```

说明：

- `学号` 是主键；
- `出生日期` 可能是年份，也可能是日期格式；
- `班级信息` 中可能包含入学年份；
- `分部代码` 可用于与课程侧文件中的 `单位代码` 建立关系；
- 类别字段需要进行缺失值填充、低频合并和编码。

---

### 5.2 学分相关数据.csv

字段为：

```text
学号
已获得学分
毕业最低学分
百分比
```

说明：

- `百分比` 表示当前学生学分完成比例；
- 如果 `百分比` 缺失，可用 `已获得学分 / 毕业最低学分` 重新计算；
- 需要结合学生入学年份、已学习年限，构造学分进度是否滞后等特征。

---

### 5.3 转学转专业相关数据.csv

字段为：

```text
学号
是否转学
是否转专业
```

说明：

- 需要转成 0/1 特征；
- 如果同一学生有多条记录，按学生聚合为是否发生过转学或转专业。

---

### 5.4 违纪相关.csv

字段为：

```text
学号
违纪次数
```

说明：

- 这是本版的正式输入文件，不是可选项；
- 用于刻画学生侧风险信息；
- 需要构造是否有违纪、违纪次数 log 变换等特征。

---

### 5.5 25秋学生行为统计.csv

字段为：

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

- 这是当前学期整体行为统计；
- 需要构造在线活跃度、平均每日行为、互动占比、是否零行为等特征。

---

### 5.6 25秋期末成绩.csv

字段为：

```text
学期
学号
课程代码
课程名称
成绩
```

说明：

- 这是学生-课程-成绩数据；
- 需要按学生聚合；
- 需要结合课程侧信息补充学分、课程类型、课程性质和考试单位。

---

### 5.7 直播相关数据.csv

字段为：

```text
学号
学期
课程代码
课程名称
观看直播次数
观看回放次数
```

说明：

- 这是学生-课程-直播学习数据；
- 需要按学生聚合；
- 需要结合课程侧信息补充学分、课程类型、课程性质和考试单位。

---

### 5.8 各分部开设课程及学分.csv

字段为：

```text
单位代码
课程代码
课程名称
学分
课程类型
课程性质
考试单位
```

说明：

- `单位代码` 对应学生基本信息中的 `分部代码`；
- `课程代码` 对应成绩表和直播表中的 `课程代码`；
- 用于补充课程学分和课程属性。

---

## 6. 标签要求

本项目是有监督二分类任务，因此最终建模表中必须存在标签字段。

默认标签字段名：

```text
是否辍学
```

标签定义：

```text
1 = 辍学 / 超期清退 / 主动退学 / 学籍注销
0 = 未辍学 / 正常在籍 / 正常毕业
```

标签可以有两种来源：

### 6.1 标签在学生基本信息.csv 中

如果 `学生基本信息.csv` 中已经包含 `是否辍学` 字段，直接使用。

### 6.2 标签在 labels.csv 中

如果标签单独提供，文件格式为：

```text
学号,是否辍学
```

代码需要按照 `学号` 合并。

### 6.3 标签检查

如果最终合并后的数据中没有标签字段，需要报错：

```text
未找到标签字段：是否辍学。请在学生基本信息.csv中添加该字段，或提供 data/raw/labels.csv。
```

缺失标签的样本不能进入训练、验证、测试集。

---

## 7. 配置文件 default.yaml

请更新 `configs/default.yaml`：

```yaml
data:
  student_info_file: "学生基本信息.csv"
  behavior_file: "25秋学生行为统计.csv"
  grade_file: "25秋期末成绩.csv"
  credit_file: "学分相关数据.csv"
  transfer_file: "转学转专业相关数据.csv"
  live_file: "直播相关数据.csv"
  course_file: "各分部开设课程及学分.csv"
  discipline_file: "违纪相关.csv"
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
  expected_years_default: 2.5
  expected_years_by_level:
    本科: 2.5
    专科: 2.5
    高起本: 5.0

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

注意：

- 如果实际项目文件名是 `25秋季期末成绩.csv`，可通过配置修改；
- 如果文件名中带有副本后缀，例如 `(1)`、`(2)`，应在放入 `data/raw/` 前重命名为配置文件中的标准名称；
- `违纪相关.csv` 在本版中是正式输入文件，默认要求存在。

---

## 8. 数据读取要求

在 `src/data_loader.py` 中实现或更新：

```python
def load_csv_auto_encoding(path, nrows=None):
    """
    自动尝试 utf-8-sig、utf-8、gbk、gb18030 读取 CSV。
    支持 nrows 参数，用于 debug_rows。
    """
```

```python
def load_raw_data(data_dir, config, debug_rows=None):
    """
    读取所有原始数据。
    返回 dict:
        {
            "student_info": student_info_df,
            "behavior": behavior_df,
            "grades": grade_df,
            "credits": credit_df,
            "transfer": transfer_df,
            "discipline": discipline_df,
            "live": live_df,
            "courses": course_df,
            "labels": labels_df or None
        }
    """
```

要求：

1. 文件名包含中文，需要正确读取；
2. 自动尝试 `utf-8-sig`、`utf-8`、`gbk`、`gb18030`；
3. 所有包含 `学号` 的文件，`学号` 必须转为字符串；
4. 所有包含 `课程代码` 的文件，`课程代码` 必须转为字符串；
5. `分部代码`、`单位代码` 建议转为字符串；
6. `debug_rows` 不为空时，只读取前 N 行；
7. 必要文件不存在时直接报错；
8. `labels.csv` 如果不存在，允许返回 None，因为标签也可能在学生基本信息中。

必要文件：

```text
学生基本信息.csv
25秋学生行为统计.csv
25秋期末成绩.csv
学分相关数据.csv
转学转专业相关数据.csv
违纪相关.csv
直播相关数据.csv
各分部开设课程及学分.csv
```

可选文件：

```text
labels.csv
```

---

## 9. 特征工程函数更新

在 `src/feature_engineering.py` 中实现以下函数：

```python
def build_student_basic_features(student_info_df, config):
    pass

def build_credit_features(credit_df, student_basic_features, config):
    pass

def build_transfer_features(transfer_df, config):
    pass

def build_discipline_features(discipline_df, config):
    pass

def build_behavior_features(behavior_df, config):
    pass

def build_course_features(course_df, config):
    pass

def build_grade_features(grade_df, course_features, student_basic_features, config):
    pass

def build_live_features(live_df, course_features, student_basic_features, config):
    pass

def merge_all_features(
    student_basic_features,
    credit_features,
    transfer_features,
    discipline_features,
    behavior_features,
    grade_features,
    live_features,
    labels_df,
    config
):
    pass
```

也可以额外提供两个总入口函数：

```python
def build_student_side_features(student_info_df, credit_df, transfer_df, discipline_df, config):
    """
    构造学生侧静态特征。
    """
```

```python
def build_dynamic_side_features(behavior_df, grade_df, live_df, course_df, student_basic_features, config):
    """
    构造交互侧动态特征。
    """
```

---

## 10. 学生侧静态特征工程

学生侧静态特征包括：

```text
学生基本信息特征
学分进度特征
转学转专业特征
违纪相关特征
```

### 10.1 学生基本信息特征

类别特征：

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
3. 转成字符串；
4. 对高基数字段进行低频合并；
5. 出现次数小于 `min_category_count` 的类别替换为 `"其他"`。

高基数字段至少包括：

```text
家庭住址
毕业学校
毕业专业
专业名称
班级信息
```

数值和衍生特征：

```text
年龄
入学年份
已学习年限
是否本科
是否专科
是否高起本
```

构造规则：

```text
年龄 = current_year - 出生年份
入学年份 = 从班级信息中用正则提取 20xx
已学习年限 = current_year - 入学年份
是否本科 = 1 if 专业层次包含 "本科" else 0
是否专科 = 1 if 专业层次包含 "专科" or "高职" else 0
是否高起本 = 1 if 专业层次包含 "高起本" else 0
```

异常处理：

```text
年龄 < 15 或 年龄 > 80 -> 缺失
入学年份无法提取 -> 缺失
已学习年限 < 0 -> 缺失
```

---

### 10.2 学分相关特征

输入字段：

```text
学号
已获得学分
毕业最低学分
百分比
```

需要构造：

```text
已获得学分
毕业最低学分
学分完成率
学分完成率_clip
是否达到毕业最低学分
预期学制
学习时间进度
学分进度差
学分滞后程度
是否学分严重滞后
是否无学分记录
```

公式：

```text
学分完成率 =
    如果 百分比 非空，则使用 百分比
    否则 已获得学分 / (毕业最低学分 + 1e-6)

学分完成率_clip = min(max(学分完成率, 0), 1)

是否达到毕业最低学分 = 1 if 已获得学分 >= 毕业最低学分 else 0

预期学制 =
    根据专业层次匹配 expected_years_by_level
    如果无法匹配，则使用 expected_years_default

学习时间进度 = 已学习年限 / 预期学制

学分进度差 = 学分完成率_clip - 学习时间进度

学分滞后程度 = max(学习时间进度 - 学分完成率_clip, 0)

是否学分严重滞后 = 1 if 学分滞后程度 >= 0.3 else 0
```

说明：

- 学分相关数据是学生侧高阶信息；
- 该信息反映“学习时间已经较长但学分完成率较低”的风险；
- 不要人为给学分特征设置固定高权重；
- 由 LightGBM 或 deep 模型的门控机制自适应学习其重要性。

如果某个学生没有学分记录：

```text
是否无学分记录 = 1
其他学分相关数值特征填充为 0
```

否则：

```text
是否无学分记录 = 0
```

---

### 10.3 转学转专业特征

输入字段：

```text
学号
是否转学
是否转专业
```

需要构造：

```text
是否转学_binary
是否转专业_binary
是否发生学籍路径变动
```

转换规则：

```text
是否转学_binary =
    1 if 字段值包含 "转学" 且不包含 "未转学"
    else 0

是否转专业_binary =
    1 if 字段值包含 "转专业" 且不包含 "未转专业"
    else 0

是否发生学籍路径变动 =
    max(是否转学_binary, 是否转专业_binary)
```

如果同一学生有多条记录，按学生聚合：

```text
是否转学_binary = max
是否转专业_binary = max
是否发生学籍路径变动 = max
```

---

### 10.4 违纪相关特征

输入字段：

```text
学号
违纪次数
```

需要构造：

```text
违纪次数
是否有违纪
log1p_违纪次数
```

公式：

```text
违纪次数 = 同一学生违纪次数求和或取最大值
是否有违纪 = 1 if 违纪次数 > 0 else 0
log1p_违纪次数 = log1p(违纪次数)
```

如果同一学生有多条记录，推荐聚合方式：

```text
违纪次数 = sum(违纪次数)
```

如果某个学生没有违纪记录：

```text
违纪次数 = 0
是否有违纪 = 0
log1p_违纪次数 = 0
```

---

## 11. 课程侧信息处理

课程侧输入字段：

```text
单位代码
课程代码
课程名称
学分
课程类型
课程性质
考试单位
```

在 `build_course_features` 中处理：

1. `单位代码` 转字符串；
2. `课程代码` 转字符串；
3. `课程名称` 转字符串；
4. `学分` 转数值；
5. `课程类型`、`课程性质`、`考试单位` 缺失填充为 `"未知"`；
6. 去除重复记录；
7. 构造两个课程侧表：

```python
course_by_branch = 按 ["单位代码", "课程代码"] 去重的课程表
course_by_code = 按 ["课程代码"] 聚合的课程表
```

### 11.1 course_by_branch

优先用于精准匹配：

```text
学生分部代码 + 课程代码
```

对应关系：

```text
学生基本信息.分部代码 = 各分部开设课程及学分.单位代码
成绩/直播.课程代码 = 各分部开设课程及学分.课程代码
```

### 11.2 course_by_code

如果无法通过分部代码 + 课程代码匹配，则使用课程代码 fallback 匹配。

聚合方式：

```text
学分 = 同一课程代码的学分均值或众数
课程类型 = 众数
课程性质 = 众数
考试单位 = 众数
```

---

## 12. 交互侧动态特征工程

交互侧动态特征包括：

```text
行为统计特征
课程增强后的期末成绩特征
课程增强后的直播学习特征
```

---

### 12.1 行为统计特征

原始数值特征：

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

衍生特征：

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
是否无行为记录
```

公式：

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

log1p 特征：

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

如果某个学生没有行为记录：

```text
是否无行为记录 = 1
其他行为数值特征填充为 0
```

---

### 12.2 课程增强后的期末成绩特征

原始成绩字段：

```text
学期
学号
课程代码
课程名称
成绩
```

#### 12.2.1 合并课程侧信息

先将学生分部代码合并到成绩表：

```python
grade_df = grade_df.merge(
    student_basic_features[["学号", "分部代码"]],
    on="学号",
    how="left"
)
```

然后优先使用：

```text
分部代码 + 课程代码
```

匹配 `各分部开设课程及学分.csv`：

```text
成绩.分部代码 = 课程.单位代码
成绩.课程代码 = 课程.课程代码
```

若匹配失败，再用 `课程代码` fallback 匹配。

最终成绩记录中应尽量补充：

```text
学分
课程类型
课程性质
考试单位
```

#### 12.2.2 基础成绩聚合特征

按 `学号` 聚合：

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

#### 12.2.3 学分增强成绩特征

新增以下特征：

```text
成绩记录总学分
平均课程学分
最高课程学分
最低课程学分
学分加权平均成绩
通过学分
未通过学分
零分课程学分
高分课程学分
通过学分率
未通过学分率
零分学分率
高分学分率
课程学分缺失课程数
课程学分缺失比例
```

公式：

```text
成绩记录总学分 = sum(学分)

学分加权平均成绩 =
    sum(成绩 * 学分) / (sum(学分) + 1e-6)

通过学分 = sum(学分 where 成绩 >= 60)

未通过学分 = sum(学分 where 成绩 < 60)

零分课程学分 = sum(学分 where 成绩 == 0)

高分课程学分 = sum(学分 where 成绩 >= 85)

通过学分率 = 通过学分 / (成绩记录总学分 + 1e-6)

未通过学分率 = 未通过学分 / (成绩记录总学分 + 1e-6)

零分学分率 = 零分课程学分 / (成绩记录总学分 + 1e-6)

高分学分率 = 高分课程学分 / (成绩记录总学分 + 1e-6)
```

如果课程学分缺失：

```text
课程学分缺失课程数 = count(学分缺失)
课程学分缺失比例 = 课程学分缺失课程数 / 修读课程数
```

#### 12.2.4 课程类型/课程性质/考试单位聚合特征

对以下字段分别构造 count 和 ratio：

```text
课程类型
课程性质
考试单位
```

建议实现通用函数：

```python
def add_category_count_ratio_features(df, group_col, cat_col, prefix):
    """
    对每个学生统计类别字段的数量和比例。
    例如：
        课程类型_统设_count
        课程类型_统设_ratio
        课程性质_必修_count
        课程性质_必修_ratio
        考试单位_总部_count
        考试单位_总部_ratio
    """
```

注意：

- 不要硬编码类别名称；
- 根据训练数据中出现的实际类别自动生成字段；
- 验证集和测试集中未出现过的类别按预处理器的未知类别逻辑处理。

---

### 12.3 课程增强后的直播特征

原始直播字段：

```text
学号
学期
课程代码
课程名称
观看直播次数
观看回放次数
```

#### 12.3.1 合并课程侧信息

与成绩表相同，先合并学生分部代码：

```python
live_df = live_df.merge(
    student_basic_features[["学号", "分部代码"]],
    on="学号",
    how="left"
)
```

然后优先使用：

```text
分部代码 + 课程代码
```

匹配课程侧信息。

若匹配失败，再用 `课程代码` fallback 匹配。

最终直播记录中应尽量补充：

```text
学分
课程类型
课程性质
考试单位
```

#### 12.3.2 基础直播聚合特征

按 `学号` 聚合：

```text
直播记录课程数
观看直播总次数
观看回放总次数
直播回放总观看次数
平均每课观看直播次数
平均每课观看回放次数
平均每课总观看次数
观看直播课程数
观看回放课程数
有任意观看课程数
零观看课程数
观看直播课程比例
观看回放课程比例
有任意观看课程比例
零观看课程比例
直播观看占比
回放观看占比
是否完全无直播观看
是否无直播记录
```

公式：

```text
直播回放总观看次数 = 观看直播总次数 + 观看回放总次数

平均每课观看直播次数 = 观看直播总次数 / (直播记录课程数 + 1)

平均每课观看回放次数 = 观看回放总次数 / (直播记录课程数 + 1)

平均每课总观看次数 = 直播回放总观看次数 / (直播记录课程数 + 1)

观看直播课程数 = count(观看直播次数 > 0)

观看回放课程数 = count(观看回放次数 > 0)

有任意观看课程数 = count(观看直播次数 + 观看回放次数 > 0)

零观看课程数 = count(观看直播次数 + 观看回放次数 == 0)

观看直播课程比例 = 观看直播课程数 / (直播记录课程数 + 1)

观看回放课程比例 = 观看回放课程数 / (直播记录课程数 + 1)

有任意观看课程比例 = 有任意观看课程数 / (直播记录课程数 + 1)

零观看课程比例 = 零观看课程数 / (直播记录课程数 + 1)

直播观看占比 = 观看直播总次数 / (直播回放总观看次数 + 1)

回放观看占比 = 观看回放总次数 / (直播回放总观看次数 + 1)

是否完全无直播观看 = 1 if 直播回放总观看次数 == 0 else 0
```

#### 12.3.3 学分增强直播特征

新增：

```text
直播记录总学分
有任意观看课程学分
零观看课程学分
观看覆盖学分率
零观看学分率
平均观看课程学分
直播课程学分缺失课程数
直播课程学分缺失比例
```

公式：

```text
直播记录总学分 = sum(学分)

有任意观看课程学分 =
    sum(学分 where 观看直播次数 + 观看回放次数 > 0)

零观看课程学分 =
    sum(学分 where 观看直播次数 + 观看回放次数 == 0)

观看覆盖学分率 =
    有任意观看课程学分 / (直播记录总学分 + 1e-6)

零观看学分率 =
    零观看课程学分 / (直播记录总学分 + 1e-6)

平均观看课程学分 =
    有任意观看课程学分 / (有任意观看课程数 + 1)
```

#### 12.3.4 直播 log1p 特征

生成：

```text
log1p_观看直播总次数
log1p_观看回放总次数
log1p_直播回放总观看次数
log1p_平均每课观看直播次数
log1p_平均每课观看回放次数
log1p_平均每课总观看次数
```

如果某个学生没有直播记录：

```text
是否无直播记录 = 1
其他直播数值特征填充为 0
```

---

## 13. 更新后的数据合并规则

以 `学生基本信息.csv` 为主表，按照 `学号` 依次左连接：

```text
学生基本信息特征
学分相关特征
转学转专业特征
违纪相关特征
行为统计特征
课程增强成绩特征
课程增强直播特征
labels
```

合并伪代码：

```python
df = student_basic_features.copy()

df = df.merge(credit_features, on="学号", how="left")
df = df.merge(transfer_features, on="学号", how="left")
df = df.merge(discipline_features, on="学号", how="left")
df = df.merge(behavior_features, on="学号", how="left")
df = df.merge(grade_features, on="学号", how="left")
df = df.merge(live_features, on="学号", how="left")

if labels_df is not None:
    df = df.merge(labels_df, on="学号", how="left")
```

缺失填充规则：

1. 学生基本信息类别缺失填充为 `"未知"`；
2. 学分相关缺失表示没有学分记录，数值填 0，并设置 `是否无学分记录=1`；
3. 转学转专业缺失表示没有相关记录，二值特征填 0；
4. 违纪缺失表示无违纪记录，违纪次数填 0；
5. 行为缺失表示无行为记录，数值填 0，并设置 `是否无行为记录=1`；
6. 成绩缺失表示无成绩记录，数值填 0，并设置 `是否无成绩记录=1`；
7. 直播缺失表示无直播记录，数值填 0，并设置 `是否无直播记录=1`；
8. 标签缺失的样本不能用于训练，应删除并打印数量。

合并后保存：

```text
data/processed/full_features.csv
```

---

## 14. 更新后的 deep 模型特征分组

本版推荐将 deep 模型特征分为两大组：

```text
student_static_features
dynamic_interaction_features
```

而不是上一版的三组：

```text
static_features
behavior_features
grade_features
```

这样更符合当前算法思路。

---

### 14.1 student_static_features

学生侧静态特征包括：

```text
学生基本信息类别特征
学生基本信息数值特征
学分相关特征
转学转专业特征
违纪相关特征
```

建议包含：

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

年龄
入学年份
已学习年限
是否本科
是否专科
是否高起本

已获得学分
毕业最低学分
学分完成率
学分完成率_clip
剩余学分
是否达到毕业最低学分
年均获得学分
预期学制
学习时间进度
学分进度差
学分滞后程度
是否学分严重滞后
是否无学分记录

是否转学_binary
是否转专业_binary
是否发生学籍路径变动

违纪次数
是否有违纪
log1p_违纪次数
```

其中类别字段使用 embedding，数值字段使用 StandardScaler。

---

### 14.2 dynamic_interaction_features

交互侧动态特征包括：

```text
行为统计特征
课程增强成绩特征
课程增强直播特征
```

建议包含：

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
是否无行为记录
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
成绩记录总学分
平均课程学分
最高课程学分
最低课程学分
学分加权平均成绩
通过学分
未通过学分
零分课程学分
高分课程学分
通过学分率
未通过学分率
零分学分率
高分学分率
课程学分缺失课程数
课程学分缺失比例

课程类型_*_count
课程类型_*_ratio
课程性质_*_count
课程性质_*_ratio
考试单位_*_count
考试单位_*_ratio

直播记录课程数
观看直播总次数
观看回放总次数
直播回放总观看次数
平均每课观看直播次数
平均每课观看回放次数
平均每课总观看次数
观看直播课程数
观看回放课程数
有任意观看课程数
零观看课程数
观看直播课程比例
观看回放课程比例
有任意观看课程比例
零观看课程比例
直播观看占比
回放观看占比
是否完全无直播观看
是否无直播记录
直播记录总学分
有任意观看课程学分
零观看课程学分
观看覆盖学分率
零观看学分率
平均观看课程学分
直播课程学分缺失课程数
直播课程学分缺失比例
log1p_观看直播总次数
log1p_观看回放总次数
log1p_直播回放总观看次数
log1p_平均每课观看直播次数
log1p_平均每课观看回放次数
log1p_平均每课总观看次数
```

---

## 15. LightGBM 模型更新

LightGBM 版本不需要改变模型结构。

处理方式：

```text
将所有学生级特征拼接成 full_features.csv，然后使用 LightGBM 训练二分类模型。
```

要求：

1. 所有新增特征均进入 LightGBM；
2. 自动识别类别特征和数值特征；
3. 类别特征使用 OrdinalEncoder；
4. 数值特征用训练集中位数填充；
5. 预处理器只能在训练集 fit；
6. 验证集和测试集只能 transform；
7. 特征重要性文件中应包含学分、违纪、转学转专业、直播、课程增强成绩等新增特征。

输出：

```text
outputs/models/lightgbm_model.pkl
outputs/models/lightgbm_preprocessor.pkl
outputs/predictions/lightgbm_val_predictions.csv
outputs/predictions/lightgbm_test_predictions.csv
outputs/figures/lightgbm_feature_importance.csv
outputs/figures/lightgbm_feature_importance_top30.png
outputs/logs/lightgbm_metrics.json
```

---

## 16. Deep 门控融合模型更新

### 16.1 推荐结构

将上一版模型更新为：

```text
StudentSideEncoder
        ↓
student_repr

DynamicInteractionEncoder
        ↓
dynamic_repr

GatedStaticDynamicFusion
        ↓
fused_repr

Classifier
        ↓
logits
```

---

### 16.2 StudentSideEncoder

输入：

```text
student_static_features
```

其中包含类别特征和数值特征。

实现：

```python
class StudentSideEncoder(nn.Module):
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
拼接学生侧数值特征
        ↓
MLP
        ↓
student_repr
```

输出维度：

```text
hidden_dim = 128
```

---

### 16.3 DynamicInteractionEncoder

> 当前可用数据版本说明：代码中的动态编码器已实现为 `TemporalBehaviorEncoder(GRU)`。GRU 是 Deep 门控融合模型内部负责行为序列编码的组件，并不是 LightGBM、Deep 模型之外的第三个模型。下面的 MLP 结构是五类数据齐全、动态特征已聚合时的原始设计；当前实现改为“行为序列 -> GRU -> dynamic_repr”，再与静态分支进行双门控融合。默认 `sequence_length=1` 时，GRU 只能编码单个时间步，待正负样本具备同口径的多学期行为后再增大序列长度。

输入：

```text
dynamic_interaction_features
```

这些特征大部分是数值特征。

实现：

```python
class DynamicInteractionEncoder(nn.Module):
    def __init__(self, input_dim, hidden_dim, dropout):
        pass

    def forward(self, dynamic_num):
        pass
```

结构：

```text
Linear(input_dim, 256)
BatchNorm
ReLU
Dropout
Linear(256, hidden_dim)
ReLU
```

输出：

```text
dynamic_repr
```

---

### 16.4 GatedStaticDynamicFusion

门控融合用于自适应学习学生侧静态画像和交互侧动态表现的重要性。

实现逻辑：

```python
student_repr = self.student_encoder(batch["static_cat"], batch["static_num"])
dynamic_repr = self.dynamic_encoder(batch["dynamic_num"])

fusion_input = torch.cat([student_repr, dynamic_repr], dim=-1)

gate_static = torch.sigmoid(self.gate_static(fusion_input))
gate_dynamic = torch.sigmoid(self.gate_dynamic(fusion_input))

fused_static = gate_static * student_repr
fused_dynamic = gate_dynamic * dynamic_repr

final_repr = torch.cat([fused_static, fused_dynamic], dim=-1)

logits = self.classifier(final_repr).squeeze(-1)
```

注意：

1. 模型 forward 输出 logits；
2. 不要在模型内部对 logits 做 sigmoid；
3. 训练时使用 `BCEWithLogitsLoss`；
4. 预测时再使用 `torch.sigmoid(logits)`；
5. 不要人为设置学分、违纪、直播等特征权重；
6. 所有权重由模型训练自适应学习。

forward 可返回门控值：

```python
return logits, {
    "gate_static": gate_static,
    "gate_dynamic": gate_dynamic
}
```

---

### 16.5 GatedFusionModel

实现：

```python
class GatedFusionModel(nn.Module):
    def __init__(
        self,
        cat_cardinalities,
        num_static_num_features,
        num_dynamic_features,
        embedding_dim=16,
        hidden_dim=128,
        dropout=0.2
    ):
        pass

    def forward(self, batch):
        pass
```

分类器：

```text
Linear(hidden_dim * 2, hidden_dim)
ReLU
Dropout
Linear(hidden_dim, 1)
```

---

### 16.6 DeepPreprocessor 更新

`DeepPreprocessor` 返回：

```python
{
    "static_cat": ...,
    "static_num": ...,
    "dynamic_num": ...,
    "label": ...,
    "id": ...
}
```

而不是旧版的：

```python
{
    "static_cat": ...,
    "static_num": ...,
    "behavior_num": ...,
    "grade_num": ...
}
```

类别特征：

```text
学生基本信息中的类别字段
```

数值特征：

```text
学生侧数值特征
交互侧动态数值特征
```

处理要求：

1. 类别特征使用 vocab + embedding；
2. 缺失类别映射为 `<NA>`；
3. 未见类别映射为 `<UNK>`；
4. 数值特征缺失用训练集中位数填充；
5. 数值特征使用 StandardScaler；
6. 所有 scaler、vocab、imputer 只能在训练集 fit；
7. 验证集和测试集只能 transform。

---

### 16.7 Dataset 更新

`DropoutDataset.__getitem__` 返回：

```python
{
    "static_cat": torch.LongTensor,
    "static_num": torch.FloatTensor,
    "dynamic_num": torch.FloatTensor,
    "label": torch.FloatTensor,
    "id": str
}
```

---

## 17. 门控统计更新

Deep 模型训练完成后，保存门控统计：

```text
outputs/logs/deep_gate_statistics.json
```

示例：

```json
{
  "mean_static_gate": 0.58,
  "mean_dynamic_gate": 0.64,
  "mean_static_gate_per_dim": [...],
  "mean_dynamic_gate_per_dim": [...]
}
```

说明：

- `mean_static_gate` 表示模型整体对学生侧画像的依赖程度；
- `mean_dynamic_gate` 表示模型整体对交互侧学习表现的依赖程度；
- 该统计仅用于解释模型，不用于人为设定特征权重。

---

## 18. 数据集划分

沿用上一版：

```text
train : val : test = 8 : 1 : 1
```

实现：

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

要求：

1. 使用固定随机种子；
2. 按标签分层抽样；
3. 标签缺失样本不能进入划分；
4. 如果某一类样本数量过少导致分层失败，需要报错并说明标签分布问题。

---

## 19. 评价指标

继续输出：

```text
Accuracy
Precision
Recall
F1
ROC-AUC
PR-AUC
Confusion Matrix
```

额外关注：

```text
辍学类精确率 Precision_1
辍学类召回率 Recall_1
```

注意：

1. `precision_score`、`recall_score`、`f1_score` 设置 `zero_division=0`；
2. 如果验证集或测试集中只有一个类别，`roc_auc_score` 需要 try-except；
3. `average_precision_score` 也需要 try-except；
4. 混淆矩阵保存为 list 格式。

---

## 20. main.py 参数

继续支持：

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

建议继续支持：

```text
--debug_rows
--skip_train
```

说明：

```text
--debug_rows: 只读取每个 CSV 前 N 行，用于快速调试
--skip_train: 只执行数据读取、特征工程、合并和划分，不训练模型
```

---

## 21. 输出文件要求

Processed 输出：

```text
data/processed/full_features.csv
data/processed/train.csv
data/processed/val.csv
data/processed/test.csv
```

LightGBM 输出：

```text
outputs/models/lightgbm_model.pkl
outputs/models/lightgbm_preprocessor.pkl
outputs/predictions/lightgbm_val_predictions.csv
outputs/predictions/lightgbm_test_predictions.csv
outputs/figures/lightgbm_feature_importance.csv
outputs/figures/lightgbm_feature_importance_top30.png
outputs/logs/lightgbm_metrics.json
```

Deep 输出：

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

## 22. 预测文件格式

预测结果保存为 CSV：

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

## 23. Codex 更新任务说明

如果这是在已有项目基础上更新代码，请重点修改：

1. `configs/default.yaml`
   - 新增 `credit_file`、`transfer_file`、`discipline_file`、`live_file`、`course_file`；
2. `src/data_loader.py`
   - 读取五个新增文件；
   - 将 `违纪相关.csv` 作为正式输入文件；
3. `src/feature_engineering.py`
   - 新增学分特征；
   - 新增转学转专业特征；
   - 新增违纪特征；
   - 新增课程侧信息处理；
   - 更新成绩特征，加入课程学分和课程属性；
   - 新增直播特征，加入课程学分和课程属性；
   - 更新最终特征合并逻辑；
4. `src/preprocessing.py`
   - deep 模型特征分组更新为 `student_static_features` 和 `dynamic_interaction_features`；
5. `src/models/deep_model.py`
   - 更新为 `StudentSideEncoder + DynamicInteractionEncoder + GatedStaticDynamicFusion`；
6. `src/train.py`
   - 适配新的 batch 字段；
7. `src/evaluate.py`
   - 基本可以沿用上一版；
8. `src/main.py`
   - 适配新的 `load_raw_data` 返回结构和新的特征工程函数。

---

## 24. 代码健壮性要求

请特别注意：

1. 中文文件名和中文字段名；
2. `学号` 必须始终作为字符串；
3. `课程代码` 必须始终作为字符串；
4. `分部代码` 和 `单位代码` 必须始终作为字符串；
5. 成绩、学分、百分比、违纪次数、观看次数等字段需要转为数值；
6. 所有预处理器只能在训练集 fit；
7. 验证集和测试集只能 transform；
8. 未见过类别映射为 `<UNK>` 或 `-1`；
9. 学分、成绩、直播、行为缺失时需要保留学生样本，并增加相应“是否无记录”特征；
10. 标签缺失的样本不能训练；
11. 输出目录不存在时自动创建；
12. 所有关键步骤打印日志，但不要打印完整数据；
13. 如果数据规模较小，deep 模型需要使用 dropout、weight decay 和 early stopping；
14. 不要人为设置学分特征或违纪特征的固定权重；
15. 特征权重由 LightGBM 或 deep 门控机制自适应学习。

---

## 25. 当前版本不需要实现的内容

当前版本不需要实现：

1. 长序列 LSTM / Transformer 模型（当前可用数据版仅使用默认长度为 1 的 GRU 编码器）；
2. PDF 自动解析；
3. Web 前端；
4. 在线部署；
5. 数据库读写；
6. 自动干预策略推荐；
7. SHAP 等复杂解释；
8. 因果分析；
9. 人为规则打分模型；
10. 单独的课程预测模型。

---

## 26. 最终验收标准

更新完成后，项目应满足：

1. 能读取八个原始数据文件：

```text
学生基本信息.csv
25秋学生行为统计.csv
25秋期末成绩.csv
学分相关数据.csv
转学转专业相关数据.csv
违纪相关.csv
直播相关数据.csv
各分部开设课程及学分.csv
```

2. 能读取可选标签文件：

```text
labels.csv
```

3. 能生成：

```text
data/processed/full_features.csv
```

4. `full_features.csv` 中包含学生侧静态特征和交互侧动态特征；
5. 成绩特征和直播特征已经融合课程侧学分和课程属性；
6. LightGBM 能使用全部特征训练；
7. Deep 模型能进行学生侧静态特征与交互侧动态特征的门控融合；
8. 可以通过以下命令切换模型：

```bash
python src/main.py --model_type lightgbm
python src/main.py --model_type deep
```

9. 输出预测文件、评价指标、模型文件和门控统计；
10. 代码结构清晰，便于后续扩展更多学期数据。
