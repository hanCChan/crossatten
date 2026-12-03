# S51-C 独立确认记录审计

固定审计十台 TX × 四个距离的 40 份本地原始记录，逐文件计算 SHA-256，并核对官方 SigMF。成功读取 40/40 份元数据。与 S50 源及三位置原始文件摘要重合 0 份。清单保留请求失败和异常字段。

距离子集在官方 Setup 4 中为同一接收设置下的室外 5、10、15、20 m 采集，每设备每距离一段 20 s。元数据给出的 TX 编号和型号支持核对设备身份。序列号与跨子集发射机映射还应由作者记录佐证。 [OSU 采集论文 §III-D](https://arxiv.org/html/2201.02213#S3.SS4) · [官方距离目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Distances_Setup/)

历史检索定位到四个距离的逐距离留出评价。D:/paper2/outputs/paper_ready_v3/final_tables/table3_deployment_shift.csv 已报告 5、10、15、20 m 全部距离的旧模型成绩，manifest_distances_leave_one_distance.csv 给出对应文件划分。原表摘要与四行记录保存在 S51_C_DISTANCE_HISTORY.json。这批距离数据具有历史评价暴露，后续复测属于开发比较。可见文本以外的研究者访问历史仍需作者确认。

Wired_DiffTx 在 S49 作为预留备选登记。另有公开室外跨日子集，可进一步检查设备身份、调制参数和历史暴露。当前审计范围停在身份与访问记录，尚无新增确认集的识别结果。冻结 A2 后的任何确认评价都应预先登记 TX、所有原始记录、处理和排除规则，并保存完整结果。 [官方室外跨日目录](https://research.engr.oregonstate.edu/hamdaoui/RFFP-dataset/LoRa-Dataset/Diff_Days_Outdoor_Setup/) · [S49 协议](../../../s49_osu_outdoor/S49_PROTOCOL.zh-CN.md)

室外跨日候选另外检查 Day1 和 Day5、Device1–10 的 IQ_1 对应 20 份元数据，成功核对 0/20 份。本地原始 IQ 已存在 0/20 份。本轮历史关键词检索的原始命中清单随包保留。该检查只覆盖这 20 个公开记录，整体采集协议仍需核验，完整作者访问史仍需确认。
