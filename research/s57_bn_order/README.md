# S57 BN calibration order

复用S56全部六份epoch40 EMA与原源训练包，固定seed56056随机混合后重算BN，只允许BN缓冲变化。新增训练和优化更新均为0。范围与解释规则见S57_PROTOCOL.zh-CN.md。

```powershell
python research/s57_bn_order/s57.py register
python research/s57_bn_order/s57.py calibrate
python research/s57_bn_order/s57.py evaluate
python research/s57_bn_order/report_s57.py
```

每步顺序执行；先登记、再校准和封存全部六组、再统一Dev评价。原S56文件不修改，Confirm与受保护RX不读取。完成后只查阅现有报告，不重启入口覆盖输出。

报告S57_REPORT.zh-CN.md；全数据与权重结果包D:/crossatten/outputs/S57_RESULTS.zip。PNG/PDF诊断图独立输出，不替换TIFS主稿或已确认图稿。
