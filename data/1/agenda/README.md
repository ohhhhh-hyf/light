# data/1/agenda 测试集整理说明

七个用例，每个文件夹含：原始议程图（png/jpg）、原始 ASR（docx）、以及本次整理新增的两个产物：

| 文件 | 用途 |
|---|---|
| `transcript.txt` | 归一化 ASR 实录，UTF-8、LF。格式为「`说话人 时间戳` 独立行 + 正文行 + 空行分隔话轮」，即 alignment 引擎的格式 1/2。时间戳与说话人标签**原样保留**（含 test5/6 的 `.06` 小数秒、test7 的「发言者 N」匿名码） |
| `agenda.json` | 符合 `main.py` `AgendaPlan` 契约的议程：`meta{theme,attendees}` + `items[{seq,title,presenters,time_range}]`。测试时整体放入 `payload["extra"]["agenda_plan"]` |

原始 docx / png 未改动。`api_test/minutes_stream.py` 未改动。

## 一、七例概览

| 用例 | 会议主题 | 会议时间 | 议程项 | ASR 格式 | 话轮 | 字数 | 说话人特征 |
|---|---|---|---|---|---|---|---|
| test1 商评1 | 智慧域商用发布评审 | 2026/6/15 16:00-18:00 | 4 | 格式1 实名 | 464 | 24.9k | 14 人，含工号标签 `00563595`（92 轮） |
| test2 商评2 | 智慧域商用发布评审 | 05/11 19:00-21:00 | 9 | 格式1 实名 | 1431 | 67.3k | 38 人，含英文名 Hao/Yuke/Zuozhen |
| test3 小艺语音技术委员会 | 第16次例会 | 05/13 14:15-16:00 | 4 | 格式1 实名 | 447 | 45.9k | 13 人，夹英文论文标题行 |
| test4 月度洞察会 | AI前沿早读-月度洞察会 | 08/29 10:00-11:30 | 3 | 格式1 实名 | 151 | 31.2k | 8 人 |
| test5 西工大会议 | CCF语音专委走进高校·西北工业大学 | 2022-11-05 09:30-11:30 | 4 | 格式1 + 匿名 S01~S18 | 1080 | 72.4k | 23 人，时间戳带小数秒 |
| test6 学术年会 | CCF语音对话与听觉专委会学术年会 | 2021 年·深圳（全天日程） | 7 | 格式1 + 主持人 + S 码 | 1207 | 93.9k | 15 人 |
| test7 说话人日志 | 何刚总北研所交流会 | 2026-09-23 9:00-11:00 | 5 | **格式2 全匿名「发言者 N」** | 488 | 35.2k | 21 个匿名代号，无汇报人 |

## 二、议程信息来源与补全/截断清单

原则：标题忠实图片原文；仅当 ASR/docx 有明确证据时补全被 UI 截断（`...`）的标题；其余去掉末尾省略号后原样保留。

- **test1**：4 项标题均完整。注意截图只到第 4 行（16:45-17:00），会议实际到 18:00，**可能还有未截入的议题**；ASR 中也确实只覆盖到部分议题。
- **test2**：第 1/4/5/6/8 项完整；第 2/3/7/9 项被截断，docx 中无全称证据，**保留截断形态**：
  - `小艺输入法云CeliaKeyboardService 1.4.3.300商用版`
  - `小艺慧记CeliaMinutesService 1.4.3.300版本发布商`
  - `SpeechTTS 1.4.4.300 & SpeechTTS 1.4.4.301版本`
  - `【HiVisionCloud 3.2.4.310.1】补丁版本，乾坤台需`
- **test3**：第 2 项图片截断为 `Sommelier: Scalable Open Multi-turn Audio Pre-...`，**已补全**为 `Sommelier: Scalable Open Multi-turn Audio Pre-processing for Full-duplex Speech`（证据：docx 中独立成行的论文全称）。第 3 项 `Thinking in cocktail party: Chain-of-Thought and` 截断，docx 无证据，保留。
- **test4**：3 项完整。汇报人「刘雨桉」与 ASR 说话人标签一致（无跨源人名冲突）。
- **test5**：4 项完整，标题取「活动日程」表的话题列。
- **test6**：图片**只有日程表、没有会议标题**。`meta.theme` 取自 ASR 开场白（主持人：「参加一年一度的CCF语音对话与听觉专委会学术年会」+「二零二一年的年末来到深圳」）。日程中的物流环节（集合、乘车、签到、茶歇、午餐、漫步大学城、乘车返回）**不作为议题**；保留开幕式 + 5 个特邀报告 + 走进北科瑞声共 7 项。ASR 中出现的「党建武」在日程表未列名，未臆造议题。
- **test7**：图片为「会议日程表」，5 个环节（视频观看／何刚总致辞／互动交流／任务令签署与授予／全体合影），**无汇报人列**，`presenters` 全部为空；「与会人员」栏空白，`attendees` 为空。环节的内容说明（如「活动开场视频播放」）因契约无描述字段，仅记录于此：
  1. 视频观看＝活动开场视频播放；2. 何刚总致辞＝领导致辞；3. 互动交流＝现场问答、自由交流与讨论；4. 任务令签署与授予＝任务令签署仪式及授予环节；5. 全体合影＝全体参会人员合影留念。

## 三、已知数据问题（测试时请留意）

1. **test1 工号说话人**：ASR 中 92 轮的说话人标签是 `00563595`。test2 议程图「固定与会人」中 `徐锋 00563595`，可佐证该工号即徐锋；但 transcript 保留原标签未替换。议程第 1 项汇报人「申家坤」在 ASR 中无同名说话人，该项在对齐中会被客观剔除。
2. **test5/test6 的 `S03` 类匿名码**不在 `_ANON_SPEAKER_RE` 识别范围（只认 发言者/说话人/Speaker 等），会被当作实名说话人（`is_named=True`），不影响匹配但语义失真。
3. **test7 全匿名 + 泛化标题**：汇报人锚点天然失效，标题与口语字面重合极低。同步（无 embedding）路径会降级普通纪要；异步 embedding 路径可对齐出 5 项但切片很碎（见下）。
4. **test2/test5/test6 的议题顺序**：Viterbi 按现场实际开讲时序排序，与议程纸面顺序不同属正常；但无 embedding 时部分用例顺序明显错乱（如 test5 把「鲁棒语音处理与安全」排到首位，因主持人张晓雷开场大量发言触发人名锚点）。
5. docx 中存在大量 ASR 噪声短行（`Um.`、`好`、`那么` 等），已作为正文保留在所属话轮内，未删除。

## 四、本地校验结果（工程自身解析器，非接口测试）

同步路径 `process_agenda_for_minutes`（零网络、无 embedding）：

| 用例 | 话轮解析 | 有效议题 |
|---|---|---|
| test1 | 464/464 | 3/4（缺申家坤项；HAG 仅 1 块 58 字） |
| test2 | 1431/1431 | 9/9（顺序错乱） |
| test3 | 447/447 | 4/4 |
| test4 | 151/151 | 3/3 |
| test5 | 1080/1080 | 4/4（顺序错乱） |
| test6 | 1207/1207 | 6/7（「走进北科瑞声」未讨论被剔除，符合预期） |
| test7 | 488/488 | 0/5 → 降级普通纪要 |

异步路径 `aprocess_agenda_for_minutes`（SiliconFlow BGE-M3，实测可用）：test7 → 5/5（互动交流 65 块／视频观看 5 块／何刚总致辞 3 块／任务令 6 块／合影 9 块，顺序错乱且碎片化）；test1 → 3/4（仍缺申家坤项）。

## 五、接入 minutes_stream 的方式（脚本未改，自行组装）

`texts` 契约**没有** `agenda_text` 字段；议题走 `extra.agenda_plan`。示例：

```python
import json, pathlib
case = pathlib.Path("data/1/agenda/test3")
payload = {
    "task": "minutes",
    "texts": {
        "transcript": case.joinpath("transcript.txt").read_text(encoding="utf-8"),
        "keypoints": "", "notes": "", "vision_info": "",
    },
    "docs": [],
    "extra": {
        "template": "",
        "time": "",
        "agenda_plan": json.loads(case.joinpath("agenda.json").read_text(encoding="utf-8")),
    },
    "lang": "zh",
}
```

备选对照路线：`docs: ["商评1.png"]`（图已在 `data/1/docs/`）走 VLM 现场识别，可与离线 `agenda_plan` 结果对比。