# S57 BN calibration order

复用S56全部六份epoch40 EMA与原源训练包，固定seed56056随机混合后重算BN，只允许BN缓冲变化。新增训练和优化更新均为0。范围与解释规则见S57_PROTOCOL.zh-CN.md。

```powershell
python research/s57_bn_order/s57.py register
python research/s57_bn_order/s57.py calibrate
python research/s57_bn_order/s57.py evaluate
python research/s57_bn_order/report_s57.py
```

每步顺序执行；先登记、再校准和封存全部六组、再统一Dev评价。原S56文件不修改，Confirm与受保护RX不读取。完成后只查阅现有报告，不重启入口覆盖输出。

已完成：原A 97.333%，有序BN的原B 72.682%，固定参数混合BN 75.425%；提高2.743pp，恢复原下降的11.13%。混合顺序并未解释大部分退化。

报告见S57_REPORT.zh-CN.md；仅源训练拟合补充检查见S57_SOURCE_FIT_ADDENDUM.zh-CN.md，图形审阅见S57_FIGURE_REVIEW.zh-CN.md。原包D:/crossatten/outputs/S57_RESULTS.zip保留；完整审阅包D:/crossatten/outputs/S57_RESULTS_REVIEWED.zip另包含源拟合预测、图形QA及24格后续草案。PNG/PDF诊断图独立输出，不替换TIFS主稿或已确认图稿。

后续预算×AWGN矩阵仅为草案，未新增训练。优先查看S57_BN_variance_reviewed图，其线性比值范围明确，未夸大整体很小的方差变化；原图与源表均保留。
