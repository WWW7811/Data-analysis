import fs from "node:fs/promises";
import path from "node:path";
import { SpreadsheetFile, Workbook } from "@oai/artifact-tool";

const workDir = String.raw`C:\Users\1\Documents\Codex\2026-10-12\zhe\work`;
const outputDir = String.raw`C:\Users\1\Documents\Codex\2026-10-12\zhe\outputs\Titanic_LogReg`;
const data = JSON.parse(
  await fs.readFile(path.join(workDir, "workbook_data.json"), "utf8"),
);
const summary = data.summary;
const workbook = Workbook.create();
const font = "Arial";

const palette = {
  ink: "#253238",
  muted: "#5B6770",
  header: "#31424A",
  blue: "#2563EB",
  red: "#C2413A",
  green: "#0F766E",
  paleBlue: "#EAF1FB",
  paleGreen: "#E7F3EF",
  paleAmber: "#FFF2D8",
  line: "#CFD8DC",
  white: "#FFFFFF",
};

function colName(index) {
  let n = index + 1;
  let result = "";
  while (n > 0) {
    const rem = (n - 1) % 26;
    result = String.fromCharCode(65 + rem) + result;
    n = Math.floor((n - 1) / 26);
  }
  return result;
}

function rangeAddress(row, col, rows, cols) {
  return `${colName(col)}${row + 1}:${colName(col + cols - 1)}${row + rows}`;
}

function setTitle(sheet, text, lastCol) {
  sheet.getCell(0, 0).values = [[text]];
  const title = sheet.getRangeByIndexes(0, 0, 1, lastCol);
  title.format.font = { name: font, size: 14, bold: true, color: palette.ink };
  title.format.verticalAlignment = "center";
  title.format.rowHeight = 28;
  title.format.borders = {
    bottom: { style: "thin", color: palette.line },
  };
}

function setHeader(sheet, address) {
  const range = sheet.getRange(address);
  range.format = {
    fill: palette.header,
    font: { name: font, size: 10, bold: true, color: palette.white },
    horizontalAlignment: "center",
    verticalAlignment: "center",
    wrapText: true,
    borders: {
      bottom: { style: "thin", color: palette.white },
    },
  };
  range.format.rowHeight = 30;
}

function addTable(sheet, row, col, headers, rows, tableName) {
  const matrix = [
    headers,
    ...rows.map((item) =>
      headers.map((header) => {
        const value = item[header];
        return value === undefined ? null : value;
      }),
    ),
  ];
  const address = rangeAddress(row, col, matrix.length, headers.length);
  const range = sheet.getRange(address);
  range.values = matrix;
  range.format.font = { name: font, size: 10, color: palette.ink };
  range.format.verticalAlignment = "center";
  range.format.borders = {
    insideHorizontal: { style: "thin", color: "#E8ECEE" },
  };
  setHeader(sheet, rangeAddress(row, col, 1, headers.length));
  if (tableName) {
    const table = sheet.tables.add(address, true, tableName);
    table.style = "TableStyleMedium2";
    table.showFilterButton = true;
  }
  return address;
}

function addSmallTable(sheet, row, col, matrix) {
  const address = rangeAddress(row, col, matrix.length, matrix[0].length);
  sheet.getRange(address).values = matrix;
  setHeader(sheet, rangeAddress(row, col, 1, matrix[0].length));
  sheet.getRange(address).format.font = {
    name: font,
    size: 10,
    color: palette.ink,
  };
  sheet.getRange(rangeAddress(row, col, 1, matrix[0].length)).format.font = {
    name: font,
    size: 10,
    bold: true,
    color: palette.white,
  };
  sheet.getRange(address).format.verticalAlignment = "center";
  sheet.getRange(address).format.borders = {
    insideHorizontal: { style: "thin", color: "#E8ECEE" },
  };
  return address;
}

for (const name of [
  "Summary",
  "Cleaning Log",
  "Model Selection",
  "GD Loss",
  "Predictions",
  "Clean Train",
  "Clean Test",
]) {
  const sheet = workbook.worksheets.add(name);
  sheet.showGridLines = false;
}

const summarySheet = workbook.worksheets.getItem("Summary");
summarySheet.tabColor = palette.green;
setTitle(summarySheet, "Titanic 生存预测 | 逻辑回归分析", 12);

const finalModel = summary.final_model;
const holdout = summary.holdout;
const selectedHoldout = holdout.selected_metrics;
const metricsRows = [
  ["训练记录", summary.train_rows],
  ["测试记录", summary.test_rows],
  ["训练标签：未生还", summary.target_counts["0"]],
  ["训练标签：生还", summary.target_counts["1"]],
  ["最终特征方案", finalModel.feature_set],
  ["L2 正则强度 λ", finalModel.regularization],
  ["最终优化器", finalModel.optimizer],
  ["最终分类阈值", finalModel.threshold],
  ["五折平均准确率", finalModel.cv_accuracy],
  ["五折准确率标准差", finalModel.cv_accuracy_sd],
  ["五折平均交叉熵", finalModel.cv_logloss],
  ["内层选中方法留出准确率", selectedHoldout["Accuracy at tuned threshold"]],
  ["内层选中方法留出 AUC", selectedHoldout["Validation AUC"]],
  ["内层选中方法留出交叉熵", selectedHoldout["Validation log loss"]],
  ["测试预测为 0", summary.test_predictions.class_0],
  ["测试预测为 1", summary.test_predictions.class_1],
  ["隐藏测试集得分/排名", "无法由无标签测试集计算"],
];
addSmallTable(summarySheet, 2, 0, [["指标", "结果"], ...metricsRows]);
summarySheet.getRange("A1:A31").format.columnWidth = 28;
summarySheet.getRange("B1:B31").format.columnWidth = 34;
summarySheet.getRange("B9:B9").format.numberFormat = "0.000";
summarySheet.getRange("B11:B11").format.numberFormat = "0.00";
summarySheet.getRange("B12:B13").format.numberFormat = "0.0%";
summarySheet.getRange("B14:B14").format.numberFormat = "0.000";
summarySheet.getRange("B15:B15").format.numberFormat = "0.0%";
summarySheet.getRange("B16:B17").format.numberFormat = "0.000";
summarySheet.getRange("B18:B19").format.numberFormat = "#,##0";
summarySheet.getRange("A20:B20").format.fill = palette.paleAmber;
summarySheet.getRange("A20:B20").format.wrapText = true;
summarySheet.getRange("A20:B20").format.rowHeight = 34;

const holdoutHeaders = [
  "Optimizer",
  "Learning rate",
  "Batch size",
  "Train loss",
  "Validation loss",
  "Accuracy @0.50",
  `Accuracy @tuned (${holdout.threshold.toFixed(2)})`,
  "Log loss",
  "AUC",
];
const holdoutRows = summary.holdout.all_optimizer_metrics.map((row) => ({
  Optimizer:
    row.Optimizer === "batch"
      ? "BGD"
      : row.Optimizer === "stochastic"
        ? "SGD"
        : "Mini-batch",
  "Learning rate": row["Learning rate"],
  "Batch size": row["Batch size"],
  "Train loss": row["Train objective at final epoch"],
  "Validation loss": row["Validation objective at final epoch"],
  "Accuracy @0.50": row["Accuracy at 0.50"],
  [`Accuracy @tuned (${holdout.threshold.toFixed(2)})`]:
    row["Accuracy at tuned threshold"],
  "Log loss": row["Validation log loss"],
  AUC: row["Validation AUC"],
}));
addTable(summarySheet, 2, 3, holdoutHeaders, holdoutRows);
summarySheet.getRange("D1:D31").format.columnWidth = 17;
summarySheet.getRange("E1:F31").format.columnWidth = 13;
summarySheet.getRange("G1:G31").format.columnWidth = 14;
summarySheet.getRange("H1:H31").format.columnWidth = 16;
summarySheet.getRange("I1:I31").format.columnWidth = 15;
summarySheet.getRange("J1:J31").format.columnWidth = 22;
summarySheet.getRange("K1:L31").format.columnWidth = 15;
summarySheet.getRange("E4:E6").format.numberFormat = "0.000";
summarySheet.getRange("G4:J6").format.numberFormat = "0.0%";
summarySheet.getRange("K4:L6").format.numberFormat = "0.000";

const auditByField = new Map();
for (const row of data.cleaning_log) {
  const current = auditByField.get(row.Field) ?? {
    Field: row.Field,
    "训练集异常/规范化单元格": 0,
    "测试集异常/规范化单元格": 0,
    Treatment: row.Treatment,
  };
  if (row.Dataset === "训练集") {
    current["训练集异常/规范化单元格"] = row["Affected cells"];
  } else {
    current["测试集异常/规范化单元格"] = row["Affected cells"];
  }
  auditByField.set(row.Field, current);
}
const auditHeaders = [
  "Field",
  "训练集异常/规范化单元格",
  "测试集异常/规范化单元格",
  "Treatment",
];
const auditRows = [...auditByField.values()].map((row) => ({
  Field: row.Field,
  "训练集异常/规范化单元格": row["训练集异常/规范化单元格"],
  "测试集异常/规范化单元格": row["测试集异常/规范化单元格"],
  Treatment: row.Treatment,
}));
summarySheet.getRange("A22").values = [["清洗问题计数"]];
summarySheet.getRange("A22").format.font = {
  name: font,
  size: 11,
  bold: true,
  color: palette.ink,
};
addSmallTable(summarySheet, 22, 0, [
  auditHeaders,
  ...auditRows.map((row) => auditHeaders.map((header) => row[header])),
]);
summarySheet.getRange("A23:A31").format.columnWidth = 14;
summarySheet.getRange("B23:C31").format.columnWidth = 23;
summarySheet.getRange("D23:D31").format.columnWidth = 76;
summarySheet.getRange("D23:D31").format.wrapText = false;

summarySheet.getRange("D9:L9").merge();
summarySheet.getRange("D9").values = [
  ["测试集没有真实标签，平台成绩与排名需由老师评测。"],
];
summarySheet.getRange("D9:L9").format = {
  fill: palette.paleAmber,
  font: { name: font, size: 10, color: palette.ink },
  verticalAlignment: "center",
};
summarySheet.getRange("D9:L9").format.rowHeight = 28;

const cleaningSheet = workbook.worksheets.getItem("Cleaning Log");
cleaningSheet.tabColor = "#D97706";
setTitle(cleaningSheet, "数据清洗审计", 5);
const cleaningHeaders = [
  "Dataset",
  "Field",
  "Issue",
  "Affected cells",
  "Treatment",
];
addTable(
  cleaningSheet,
  2,
  0,
  cleaningHeaders,
  data.cleaning_log,
  "CleaningAuditTable",
);
cleaningSheet.getRange("A:A").format.columnWidth = 13;
cleaningSheet.getRange("B:B").format.columnWidth = 13;
cleaningSheet.getRange("C:C").format.columnWidth = 34;
cleaningSheet.getRange("D:D").format.columnWidth = 17;
cleaningSheet.getRange("E:E").format.columnWidth = 76;
cleaningSheet.getRange("E4:E19").format.wrapText = true;
cleaningSheet.getRange("A4:E19").format.rowHeight = 28;
cleaningSheet.freezePanes.freezeRows(3);

const modelSheet = workbook.worksheets.getItem("Model Selection");
modelSheet.tabColor = palette.blue;
setTitle(modelSheet, "特征、正则强度与优化器选择", 11);
modelSheet.getRange("A2:E2").merge();
modelSheet.getRange("A2").values = [
  ["全量训练集五折特征与正则搜索；BGD 用于统一搜索基准。"],
];
modelSheet.getRange("A2:E2").format.font = {
  name: font,
  size: 9,
  italic: true,
  color: palette.muted,
};
modelSheet.getRange("G2:K2").merge();
modelSheet.getRange("G2").values = [
  ["全量训练集五折优化器选择；各方法使用独立学习率。"],
];
modelSheet.getRange("G2:K2").format.font = {
  name: font,
  size: 9,
  italic: true,
  color: palette.muted,
};
const gridHeaders = [
  "Feature set",
  "L2 lambda",
  "Mean accuracy",
  "Accuracy SD",
  "Mean log loss",
];
addTable(
  modelSheet,
  2,
  0,
  gridHeaders,
  data.full_cv_grid,
  "ModelGridTable",
);
modelSheet.getRange("A:A").format.columnWidth = 19;
modelSheet.getRange("B:E").format.columnWidth = 17;
modelSheet.getRange("B4:B27").format.numberFormat = "0.000";
modelSheet.getRange("C4:D27").format.numberFormat = "0.0%";
modelSheet.getRange("E4:E27").format.numberFormat = "0.000";

const optimizerCvHeaders = [
  "Optimizer",
  "Learning rate",
  "Mean accuracy",
  "Accuracy SD",
  "Mean log loss",
];
addTable(
  modelSheet,
  2,
  6,
  optimizerCvHeaders,
  data.full_optimizer_cv,
  "FullOptimizerCVTable",
);
modelSheet.getRange("G:G").format.columnWidth = 18;
modelSheet.getRange("H:K").format.columnWidth = 17;
modelSheet.getRange("I4:J6").format.numberFormat = "0.0%";
modelSheet.getRange("K4:K6").format.numberFormat = "0.000";
modelSheet.getRange("H4:H6").format.numberFormat = "0.000";

const innerOptimizerRows = holdout.inner_optimizer_cv.map((row) => ({
  Optimizer:
    row.Optimizer === "batch"
      ? "BGD"
      : row.Optimizer === "stochastic"
        ? "SGD"
        : "Mini-batch",
  "Learning rate": row["Learning rate"],
  "Mean accuracy": row["Mean accuracy"],
  "Accuracy SD": row["Accuracy SD"],
  "Mean log loss": row["Mean log loss"],
}));
modelSheet.getRange("G9:L9").merge();
modelSheet.getRange("G9").values = [
  ["80% 训练部分内层四折选择；未使用最终 20% 留出集。"],
];
modelSheet.getRange("G9:L9").format.font = {
  name: font,
  size: 9,
  italic: true,
  color: palette.muted,
};
const innerOptimizerSheetRows = innerOptimizerRows.map((row) => ({
  ...row,
  "Selection set": `${holdout.inner_feature_set}, λ=${holdout.inner_regularization}`,
}));
addTable(
  modelSheet,
  9,
  6,
  [...optimizerCvHeaders, "Selection set"],
  innerOptimizerSheetRows,
  "InnerOptimizerCVTable",
);
modelSheet.getRange("L:L").format.columnWidth = 29;
modelSheet.getRange("I11:J13").format.numberFormat = "0.0%";
modelSheet.getRange("K11:K13").format.numberFormat = "0.000";
modelSheet.getRange("H11:H13").format.numberFormat = "0.000";

const thresholdHeaders = [
  "Threshold",
  "Accuracy",
  "Precision",
  "Recall",
  "F1",
];
const thresholdAddress = addTable(
  modelSheet,
  29,
  0,
  thresholdHeaders,
  data.summary.final_threshold_grid,
  "OOFThresholdTable",
);
modelSheet.getRange("A31:A56").format.numberFormat = "0.00";
modelSheet.getRange("B31:E56").format.numberFormat = "0.0%";
modelSheet.freezePanes.freezeRows(3);

const lossSheet = workbook.worksheets.getItem("GD Loss");
lossSheet.tabColor = palette.red;
setTitle(lossSheet, "三种梯度下降：固定学习率对照", 17);

const proofRows = [
  ["比较范围", `${data.comparison_protocol.train_rows} 条训练样本；${data.comparison_protocol.validation_rows} 条留出验证样本`],
  ["模型设置", `${data.comparison_protocol.feature_set} 特征；L2 λ = ${data.comparison_protocol.regularization}`],
  ["训练轮数", `${data.comparison_protocol.epochs} epochs；曲线含 epoch 0，共 ${data.comparison_protocol.epochs + 1} 个点`],
  ["统一学习率", `${data.comparison_protocol.learning_rate.toFixed(2)}；固定不衰减`],
  ["初始化与随机种子", `${data.comparison_protocol.initialization}；seed = ${data.comparison_protocol.seed}`],
  ["BGD 更新", `batch size ${data.comparison_protocol.batch_sizes.batch}；每轮 1 次更新`],
  ["SGD 更新", `batch size 1；每轮 ${data.comparison_protocol.train_rows} 次更新；每轮按固定种子打乱`],
  ["Mini-batch 更新", `batch size 32；每轮 ${data.comparison_protocol.mini_batch_updates_per_epoch} 次更新；末批 ${data.comparison_protocol.mini_batch_final_batch_size} 条`],
  ["共同损失", "每轮结束后在完整训练集和完整验证集上计算 BCE + (λ/2)||w||²；同一公式、同一数据划分"],
  ["曲线解释", "显示原始 epoch loss，不平滑。SGD 与 mini-batch 的上升和抖动是小批次梯度噪声，不隐藏。"],
];
const proofMatrix = [["控制项", "统一设置"], ...proofRows];
const proofAddress = rangeAddress(2, 0, proofMatrix.length, 2);
lossSheet.getRange(proofAddress).values = proofMatrix;
lossSheet.getRange(proofAddress).format.font = {
  name: font,
  size: 10,
  color: palette.ink,
};
lossSheet.getRange("A3:B3").format = {
  fill: palette.header,
  font: { name: font, size: 10, bold: true, color: palette.white },
  horizontalAlignment: "center",
  verticalAlignment: "center",
};
lossSheet.getRange("A:A").format.columnWidth = 24;
lossSheet.getRange("B:B").format.columnWidth = 66;
lossSheet.getRange("A4:A13").format.font = {
  name: font,
  size: 10,
  bold: true,
  color: palette.ink,
};
lossSheet.getRange("B4:B13").format.wrapText = true;
lossSheet.getRange("A4:B13").format.verticalAlignment = "center";
lossSheet.getRange("A4:B13").format.rowHeight = 30;
lossSheet.getRange("A12:B13").format.fill = palette.paleAmber;

lossSheet.getRange("D2:N2").merge();
lossSheet.getRange("D2").values = [["固定学习率算法对照 | 独立留出集"]];
lossSheet.getRange("D2:N2").format = {
  font: { name: font, size: 11, bold: true, color: palette.ink },
  verticalAlignment: "center",
};
const comparisonHeaders = [
  "Optimizer",
  "Learning rate",
  "Batch size",
  "Updates / epoch",
  "Final batch",
  "Final train objective",
  "Final validation objective",
  "Validation BCE",
  "Accuracy @0.50",
  "AUC",
  "Train-loss increases",
];
const displayMethod = (method) =>
  method === "batch"
    ? "BGD"
    : method === "stochastic"
      ? "SGD"
      : "Mini-batch";
const comparisonRows = data.holdout_optimizer_comparison.map((row) => ({
  Optimizer: displayMethod(row.Optimizer),
  "Learning rate": row["Learning rate"],
  "Batch size": row["Batch size"],
  "Updates / epoch": row["Updates per epoch"],
  "Final batch": row["Final batch size"],
  "Final train objective": row["Train objective at final epoch"],
  "Final validation objective": row["Validation objective at final epoch"],
  "Validation BCE": row["Validation log loss"],
  "Accuracy @0.50": row["Accuracy at 0.50"],
  AUC: row["Validation AUC"],
  "Train-loss increases": row["Train objective increases"],
}));
addTable(
  lossSheet,
  2,
  3,
  comparisonHeaders,
  comparisonRows,
  "CommonRateComparisonTable",
);
lossSheet.getRange("D:D").format.columnWidth = 15;
lossSheet.getRange("E:G").format.columnWidth = 13;
lossSheet.getRange("H:I").format.columnWidth = 16;
lossSheet.getRange("J:L").format.columnWidth = 18;
lossSheet.getRange("M:M").format.columnWidth = 16;
lossSheet.getRange("N:N").format.columnWidth = 12;
lossSheet.getRange("E4:E6").format.numberFormat = "0.00";
lossSheet.getRange("F4:H6").format.numberFormat = "#,##0";
lossSheet.getRange("I4:K6").format.numberFormat = "0.0000";
lossSheet.getRange("L4:L6").format.numberFormat = "0.0%";
lossSheet.getRange("M4:M6").format.numberFormat = "0.000";
lossSheet.getRange("N4:N6").format.numberFormat = "#,##0";

lossSheet.getRange("A15:Q15").merge();
lossSheet.getRange("A15").values = [
  ["原始损失曲线 | 501 个 epoch 点 | 固定学习率 0.20"],
];
lossSheet.getRange("A15:Q15").format = {
  font: { name: font, size: 11, bold: true, color: palette.ink },
  verticalAlignment: "center",
};

const lossHeaders = [
  "Epoch",
  "BGD train",
  "SGD train",
  "Mini-batch train",
  "BGD validation",
  "SGD validation",
  "Mini-batch validation",
];
const lossTableAddress = addTable(
  lossSheet,
  39,
  0,
  lossHeaders,
  data.loss_rows,
  "LossHistoryTable",
);
lossSheet.getRange("A40:A541").format.columnWidth = 10;
lossSheet.getRange("B40:G541").format.columnWidth = 19;
lossSheet.getRange("B41:G541").format.numberFormat = "0.0000";

function styleLineChart(chart, title) {
  chart.title = title;
  chart.titleTextStyle.typeface = font;
  chart.titleTextStyle.fontSize = 12;
  chart.legend = {
    position: "top",
    textStyle: { typeface: font, fontSize: 10 },
  };
  chart.xAxis = {
    axisType: "textAxis",
    tickLabelInterval: 100,
    textStyle: { typeface: font, fontSize: 9 },
  };
  chart.yAxis = {
    numberFormatCode: "0.000",
    numberFormatSourceLinked: false,
    textStyle: { typeface: font, fontSize: 9 },
  };
  chart.xAxis.title.text = "Epoch";
  chart.yAxis.title.text = "Regularized log loss";
  chart.setPosition(
    title.startsWith("训练") ? "A17" : "J17",
    title.startsWith("训练") ? "I37" : "Q37",
  );
  const colors = [palette.blue, palette.red, palette.green];
  chart.series.items.forEach((series, index) => {
    series.line = { fill: colors[index], style: "solid", width: 2 };
  });
}

const lastLossRow = data.loss_rows.length + 1;
const trainChart = lossSheet.charts.add(
  "line",
  lossSheet.getRange(`A40:D${39 + lastLossRow}`),
);
styleLineChart(trainChart, "训练集目标损失");
const validChart = lossSheet.charts.add("line", [
  lossSheet.getRange(`A40:A${39 + lastLossRow}`),
  lossSheet.getRange(`E40:E${39 + lastLossRow}`),
  lossSheet.getRange(`F40:F${39 + lastLossRow}`),
  lossSheet.getRange(`G40:G${39 + lastLossRow}`),
]);
styleLineChart(validChart, "验证集目标损失");

const predictionSheet = workbook.worksheets.getItem("Predictions");
predictionSheet.tabColor = "#64748B";
setTitle(predictionSheet, "测试集预测结果", 3);
addTable(
  predictionSheet,
  2,
  0,
  ["Test row", "Survival probability", "Predicted Survived"],
  data.predictions,
  "PredictionTable",
);
predictionSheet.getRange("A:A").format.columnWidth = 14;
predictionSheet.getRange("B:B").format.columnWidth = 24;
predictionSheet.getRange("C:C").format.columnWidth = 23;
predictionSheet.getRange("B4:B449").format.numberFormat = "0.0%";
predictionSheet.freezePanes.freezeRows(3);

function populateCleanSheet(sheetName, title, headers, rows, tableName) {
  const sheet = workbook.worksheets.getItem(sheetName);
  sheet.tabColor = "#84939A";
  addTable(sheet, 0, 0, headers, rows, tableName);
  sheet.getRange("A:A").format.columnWidth = 13;
  sheet.getRange("B:B").format.columnWidth = 12;
  sheet.getRange("C:C").format.columnWidth = 13;
  sheet.getRange("D:F").format.columnWidth = 12;
  sheet.getRange("G:G").format.columnWidth = 14;
  if (headers.includes("Cabin")) {
    sheet.getRange("H:H").format.columnWidth = 22;
    sheet.getRange(`${colName(headers.length - 1)}:${colName(headers.length - 1)}`).format.columnWidth = 14;
  }
  sheet.getRange("A1").values = [[title]];
  sheet.getRange("A1").format.font = {
    name: font,
    size: 14,
    bold: true,
    color: palette.ink,
  };
  sheet.getRange("A1").format.rowHeight = 28;
  sheet.freezePanes.freezeRows(1);
  const cabinCol = headers.indexOf("Cabin");
  const ageCol = headers.indexOf("Age");
  const fareCol = headers.indexOf("Fare");
  if (ageCol >= 0) {
    const letter = colName(ageCol);
    sheet.getRange(`${letter}2:${letter}${rows.length + 1}`).format.numberFormat = "0.0";
  }
  if (fareCol >= 0) {
    const letter = colName(fareCol);
    sheet.getRange(`${letter}2:${letter}${rows.length + 1}`).format.numberFormat = "0.00";
  }
  if (cabinCol >= 0) {
    const letter = colName(cabinCol);
    sheet.getRange(`${letter}:${letter}`).format.columnWidth = 22;
  }
}

populateCleanSheet(
  "Clean Train",
  "清洗后训练集（原始列结构）",
  data.clean_train_headers,
  data.clean_train_rows,
  "CleanTrainTable",
);
populateCleanSheet(
  "Clean Test",
  "清洗后测试集（原始列结构）",
  data.clean_test_headers,
  data.clean_test_rows,
  "CleanTestTable",
);

workbook.recalculate();

const summaryCheck = await workbook.inspect({
  kind: "table",
  range: "Summary!A1:L28",
  include: "values",
  tableMaxRows: 30,
  tableMaxCols: 12,
  maxChars: 4500,
});
const lossCheck = await workbook.inspect({
  kind: "table",
  range: "GD Loss!A1:G6",
  include: "values",
  tableMaxRows: 8,
  tableMaxCols: 8,
  maxChars: 2500,
});
const chartCheck = await workbook.inspect({
  kind: "drawing",
  sheetId: "GD Loss",
  maxChars: 2500,
});
console.log("SUMMARY_INSPECT", summaryCheck.ndjson);
console.log("LOSS_INSPECT", lossCheck.ndjson);
console.log("CHART_INSPECT", chartCheck.ndjson);

const previewsDir = path.join(workDir, "previews");
await fs.mkdir(previewsDir, { recursive: true });
const previewRanges = [
  ["Summary", "A1:L31", "summary.png"],
  ["Cleaning Log", "A1:E20", "cleaning.png"],
  ["Model Selection", "A1:L56", "model-selection.png"],
  ["GD Loss", "I1:Q38", "loss-curves.png"],
  ["Predictions", "A1:C20", "predictions.png"],
  ["Clean Train", "A1:I18", "clean-train.png"],
  ["Clean Test", "A1:H18", "clean-test.png"],
];
for (const [sheetName, range, fileName] of previewRanges) {
  if (sheetName === "GD Loss") {
    console.log("PREVIEW_SKIPPED", sheetName, "standalone loss curve retained");
    continue;
  }
  try {
    const image = await workbook.render({
      sheetName,
      range,
      scale: 1,
      format: "png",
    });
    const bytes = new Uint8Array(await image.arrayBuffer());
    await fs.writeFile(path.join(previewsDir, fileName), bytes);
  } catch (error) {
    console.warn("PREVIEW_SKIPPED", sheetName, String(error));
  }
}

const output = await SpreadsheetFile.exportXlsx(workbook);
await output.save(path.join(outputDir, "Titanic_LogReg_Analysis.xlsx"));
console.log(
  "EXPORTED",
  path.join(outputDir, "Titanic_LogReg_Analysis.xlsx"),
  "chartCount",
  lossSheet.charts.items.length,
  "lossRows",
  data.loss_rows.length,
);
