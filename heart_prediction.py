from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler, StandardScaler
from pyspark.ml.classification import RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import CrossValidator, ParamGridBuilder
from sklearn.metrics import classification_report

import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("visualizations", exist_ok=True)
spark = SparkSession.builder.appName("HeartFailurePrediction_Advanced").getOrCreate()
file_path = "heart.csv"
df = spark.read.csv(file_path, header=True, inferSchema=True)
print("\n____Tiền xử lý dữ liệu____")

# Xử lý ngoại lai bằng cách giới hạn giá trị
numeric_cols = [c for c in df.columns if c not in ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope', 'HeartDisease']]

for col_name in numeric_cols:
    quantiles = df.approxQuantile(col_name, [0.25, 0.75], 0.05)
    Q1 = quantiles[0]
    Q3 = quantiles[1]
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    df = df.withColumn(col_name, 
        when(col(col_name) < lower_bound, lower_bound)
        .when(col(col_name) > upper_bound, upper_bound)
        .otherwise(col(col_name))
    )
    print(f"Đã xử lý ngoại lai cho cột: {col_name}")

# Tạo đặc trưng mớibangwf cách phân loại tuổi
df = df.withColumn("AgeGroup", 
    when(col("Age") < 40, "young")
    .when((col("Age") >= 40) & (col("Age") < 60), "middle_aged")
    .otherwise("elderly")
)

# Cập nhật dánhachss các cột phân loại và số
categorical_cols = ['Sex', 'ChestPainType', 'RestingECG', 'ExerciseAngina', 'ST_Slope', 'AgeGroup']
numeric_cols = [c for c in df.columns if c not in categorical_cols + ['HeartDisease']]
print(f"\nCác cột phân loại sau khi cập nhật: {categorical_cols}")

# Xử lý categorical (StringIndexer -> OneHotEncoder)
indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in categorical_cols]
encoders = [OneHotEncoder(inputCol=c + "_idx", outputCol=c + "_ohe") for c in categorical_cols]

# Chuẩn bị các đặc trưng cuối cùng
final_features = numeric_cols + [c + "_ohe" for c in categorical_cols]

# Vector hóa và chuẩn hóa
assembler = VectorAssembler(inputCols=final_features, outputCol="features_vec", handleInvalid="keep")
scaler = StandardScaler(inputCol="features_vec", outputCol="features")

rf = RandomForestClassifier(featuresCol="features", labelCol="HeartDisease", seed=42)

pipeline = Pipeline(stages=indexers + encoders + [assembler, scaler, rf])

# Chia tập dữ liệu
train, test = df.randomSplit([0.8, 0.2], seed=42)

# Tinh chỉnh siêu tham số với CrossValidator
paramGrid = ParamGridBuilder() \
    .addGrid(rf.numTrees, [20, 50, 100]) \
    .addGrid(rf.maxDepth, [5, 10, 15]) \
    .build()

evaluator = BinaryClassificationEvaluator(labelCol="HeartDisease")

cv = CrossValidator(estimator=pipeline,
                    estimatorParamMaps=paramGrid,
                    evaluator=evaluator,
                    numFolds=5,
                    seed=42)

print("\n____Bắt đầu huấn luyện mô hình với Cross-Validation____")
cv_model = cv.fit(train)
print("____Huấn luyện hoàn tất____")

best_model = cv_model.bestModel
preds = best_model.transform(test)

print("\n____Dự đoán (thực tế vs dự đoán)____")
preds.select("Age", "Sex", "HeartDisease", "prediction", "probability").show(10)

# Lưu bảng dự đoán sau khi chạy hoàn tất ra file CSV
preds.select("Age", "Sex", "HeartDisease", "prediction").toPandas() \
     .to_csv("visualizations/prediction_results.csv", index=False)

# Đánh giá AUC
auc = evaluator.evaluate(preds)
print(f"\n AUC = {auc:.4f} (RandomForestClassifier with Cross-Validation)")

# Tính toán ma trận nhầm lẫn và các chỉ số bằng DataFrame
print("\n____Ma trận nhầm lẫn và các chỉ số____")

# Đếm các giá trị
tp = preds.filter((col("HeartDisease") == 1) & (col("prediction") == 1)).count()
tn = preds.filter((col("HeartDisease") == 0) & (col("prediction") == 0)).count()
fp = preds.filter((col("HeartDisease") == 0) & (col("prediction") == 1)).count()
fn = preds.filter((col("HeartDisease") == 1) & (col("prediction") == 0)).count()

total = preds.count()

print("Confusion Matrix:")
print(f"TP (True Positive): {tp}")
print(f"TN (True Negative): {tn}")
print(f"FP (False Positive): {fp}")
print(f"FN (False Negative): {fn}")

# Tính toán các chỉ số
accuracy = (tp + tn) / total if total > 0 else 0
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"\nAccuracy: {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall (Sensitivity): {recall:.4f}")
print(f"F1-score: {f1_score:.4f}")
print("\n____Báo cáo phân loại (Classification Report)____")
print(classification_report(
    preds.select("HeartDisease").toPandas(),
    preds.select("prediction").toPandas()
))
pdf = df.toPandas()

# Phân bố tuổi theo nhóm tuổi
plt.figure(figsize=(8, 4))
sns.histplot(data=pdf, x="Age", hue="AgeGroup", kde=True, bins=20)
plt.title("Phân bố tuổi theo nhóm tuổi")
plt.tight_layout()
plt.savefig("visualizations/age_group_distribution.png")
plt.close()

# Tỷ lệ bệnh tim theo giới tính
plt.figure(figsize=(6, 4))
sns.countplot(data=pdf, x="Sex", hue="HeartDisease")
plt.title("Tỷ lệ bệnh tim theo giới tính")
plt.tight_layout()
plt.savefig("visualizations/heart_disease_by_sex.png")
plt.close()

# Loại đau tim và bệnh tim
plt.figure(figsize=(6, 4))
sns.countplot(data=pdf, x="ChestPainType", hue="HeartDisease")
plt.title("Loại đau tim và bệnh tim")
plt.tight_layout()
plt.savefig("visualizations/chestpain_vs_disease.png")
plt.close()

# Dừng Spark
spark.stop()