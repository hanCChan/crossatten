# S53 Shen TIFS 2022

原始数据已核验并冻结登记，27阶段正式训练获授权；当前运行进度见 `evidence/S53_EXECUTION_STATUS.json`。详见 [S53_PROTOCOL.zh-CN.md](S53_PROTOCOL.zh-CN.md) 和 [S53_STATUS.zh-CN.md](S53_STATUS.zh-CN.md)。

在当前仓库根目录、既有 Python 环境中运行。先将官方 ZIP 下载至 `D:/crossatten/data/shen_tifs2022/`；也可以提供已解压的 11 份文件。

```powershell
python research/s53_shen_tifs2022/restore_baselines.py
python research/s53_shen_tifs2022/check_data_entry.py
python research/s53_shen_tifs2022/engineering.py
python research/s53_shen_tifs2022/dataset.py --zip D:/crossatten/data/shen_tifs2022/LoRa_RFFI.zip
python research/s53_shen_tifs2022/execution.py register
python research/s53_shen_tifs2022/execution.py fit
python research/s53_shen_tifs2022/evaluate.py
```

`dataset.py --root PATH` 用于已解压的真实数据。不要用技术检查中生成的 HDF5 作为科学数据。任何一步失败均应处理具体原因后继续；不要跳过数据核验或全部模型封存要求。

实际执行仍须使用该研究仓库，准备包不包含原始数据、Python/GPU 环境或旧阶段依赖的完整副本。`restore_baselines.py` 优先复用本地字节校验通过的源码，其次从原作者固定提交下载；不会把未固定版本的代码当作基线。首次下载可能需要配置可用的网络代理。

当前已检查模型与数据入口；目标评价入口已编写，但尚无真实权重与数据供端到端验证。诊断、实测成本、正式图表和最终报告将依据真实封存结果完成，当前包不冒充最终结果交付。
