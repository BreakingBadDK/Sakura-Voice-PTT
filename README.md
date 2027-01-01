# Sakura 语音按键

给 Sakura 本体用的原生插件：**在任意窗口按住说话键说话，松开后本地识别，自动发给当前角色，Sakura 照常用她自己的声音回答。**

灵感来自 [Pal-AI-Lab/Coopanion](https://github.com/Pal-AI-Lab/Coopanion) 公开文档里的语音交互：全局「说话键」、按住说话 / 点按切换、松开就发、说话门槛、时间上限和提示音。本插件是独立实现，没有复制 Coopanion 的代码（它是 AGPL-3.0，本插件是 MIT）。

本插件是装在 **Sakura → 设置 → 插件** 里的 Sakura 原生插件，不依赖 DeepSeek Harness。

## 功能

- **全局说话键**：默认按住 `F9` 说话，松开发送。Sakura 可以在后台，焦点在任何窗口都可以。默认键可以改。
- **两种收音方式**
  - 按住说话：按住开始，松开结束并发送。
  - 点按切换：点一下开始，再点一下结束并发送。
- **本地识别**：用 Sakura 的 SenseVoice 模型和 Silero VAD（`sherpa-onnx`），不额外上传到云端，也不会重复下载 240 MB 的模型。
- **自动发送给 Sakura**：识别出的文字走 Sakura 宿主正常的对话通道，进入当前角色、当前会话的时间线；回复出现在桌面字幕，并用 Sakura 已配置的角色语音朗读。插件不再合成第二路语音，不会叠音。
- **反馈与保护**：开始 / 结束提示音；说话时长太短、完全静音或没听清时不会发送；超过「最长录音秒数」自动结束；Sakura 正忙时提示稍后再试，不会打断她正在说的话。
- **状态可见**：插件设置页显示就绪 / 正在听 / 正在识别 / 已发给 Sakura / 未就绪的原因，以及最近一次识别文本和可用麦克风。
- **回复按句分段播放**：启用期间通过 `chat.before_commit` 钩子把长回复按句切成目标 20 字、上限 45 字的段（单句过长时整句保留；译文句数一致时同步切分，控制动作只留在第一段）。Sakura 原有流程会先合成下一段、同时播放上一段，所以首句更快出声、段与段之间不再等整段合成。短句和句数对不上的译文保持原样。
- **情绪语气参考**：对模型标成「中性」的句子，遇到明确的问句、感谢/亲昵、请求叮嘱、意外或嗔怪线索时，会改选角色已有的「请求 / 害羞 / 惊讶 / 不满」参考音（只改 `tone`，不改文字和译文）；没有明确线索的平静句保持中性，模型已选的非中性语气不会被覆盖。
- **长句识别上下文**：Silero VAD 片段上限从 15 秒调到 28 秒；一次长句不再在 15 秒处被强制拆开分别识别。
- **采集诊断**：运行日志的「语音按键识别完成」会带 `recorded_seconds`、`samplerate`、`capture_drops`（只记录时长与丢帧计数，不含录音内容）；有丢帧时会另写 warning。采集本身不保存任何音频。

## 安装

要求：Windows 10/11、Sakura 1.4.0（Plugin API 4）、已经准备好 SenseVoice 的模型。

1. 在 Sakura 的「设置 → 插件」确认 **SenseVoice 语音识别** 已启用，并在它的设置里已经下载了「识别模型」和「VAD」。这一步只需要做一次；本插件会复用那份模型。
2. 在「设置 → 插件 → 更多」里选择「从 ZIP 安装…」，选中本仓库的插件 ZIP（例如 `sakura-voice-ptt-0.1.2.zip`）。安装器会按 `requirements.txt` 用 uv 准备 `numpy`、`sounddevice`、`sherpa-onnx`（需要联网，只安装这一次）。
3. 安装完在「已安装」里启用 **语音按键**，应用设置。
4. 点开 **语音按键** 的设置，确认「运行状态」显示 **就绪**；想换键、换麦克风就在这里改，保存并应用。
5. 回到 Sakura 主界面，按住 `F9` 说一句话，听到开始提示音后说，松开等一两秒。Sakura 会收到文字并用她自己的语音回答。

如果安装器没有自动装好依赖，可在插件设置里点「刷新状态」，它会明确显示缺少哪个包。如果插件市场尚未收录，也可以使用本地 ZIP 安装。

### 没有应用菜单时的备用安装

关闭 Sakura 后，把压缩包解出的 `sakura.voice.ptt/` 文件夹放到 Sakura 安装目录下对应的位置：

```
<Sakura 安装目录>\plugins\user\sakura.voice.ptt\
```

在 `<Sakura 安装目录>\config\plugins.yaml` 的列表末尾加：

```yaml
- id: sakura.voice.ptt
  enabled: true
```

并把依赖装进 `<Sakura 安装目录>\data\plugin-runtime\dependencies\sakura.voice.ptt\`。不推荐手动装依赖——优先使用 Sakura 自己的 ZIP 安装，它会把依赖和启停状态都办好。

## 怎么用

- 默认：**按住 F9 → 听到「嘀」一声 → 说话 → 松开 → 再「嘀」一声 → 等 Sakura 回答。**
- 请等 Sakura 这次回答结束后再说下一句。Sakura 一次只处理一轮对话；她正忙时插件会在状态里提示，不会把上一句打断。
- 第一次识别需要几秒把 SenseVoice 加载进内存（约 240 MB）；之后会复用已加载的模型。
- 如果状态显示没找到模型：先启用 SenseVoice 插件并下载模型，然后点「刷新状态」；或者把「SenseVoice 模型目录」填成包含 `model.int8.onnx`、`tokens.txt`、`silero_vad.onnx` 的那个目录。

## 设置

| 设置 | 默认 | 说明 |
| --- | --- | --- |
| 启用全局语音键 | 开 | 这是插件设置里的总开关；关掉后不监听说话键，也不打开麦克风。 |
| 收音方式 | 按住说话 | 按住说话（松开发送）或点按切换（再点一下结束）。 |
| 说话键 | `F9` | 例如 `F9`、`F10`、`Ctrl+Shift+Space`、`Alt+A`。支持 F1–F24、字母数字、Space/Tab/Enter 等和 Ctrl/Shift/Alt/Win。 |
| 识别语言 | 自动检测 | 自动 / 普通话 / 粤语 / 英语 / 日语 / 韩语。 |
| 开始 / 结束提示音 | 开 | 用 Windows 的提示音告诉你什么时候开始、什么时候结束。 |
| 麦克风 | 留空 = 系统默认 | 可填设备名的一部分（如 `AT9933USB`）或设备编号；下面会列出当前可用输入设备。 |
| 最长录音秒数 | 60 秒 | 5–300 秒。超时会自动结束并识别。 |
| 说话门槛 | 0.5 | 高级选项。Silero VAD 判定人声的阈值（0.10–0.95），越高越严格。 |
| SenseVoice 模型目录 | 留空 = 自动发现 | 高级选项。只接受同时包含 `model.int8.onnx`、`tokens.txt`、`silero_vad.onnx` 的目录。 |

「刷新状态」动作会重新读取运行状态、可用麦克风和模型位置。

## 数据与隐私

- **麦克风只在录音时打开。** 按住说话时从声音键按下开始，到松开（或到最长秒数）为止；点按切换时从第一次点按到第二次点按。关闭「启用全局语音键」或停用插件后完全不监听。
- **录音只存在内存里。** 不写入磁盘、不保存历史录音。识别在本机的独立语音工作进程中完成，本插件不会把音频发给任何服务器。启用插件期间这个工作进程会保持运行（第一次识别时载入 SenseVoice 模型）；停用插件或关闭「启用全局语音键」后它会随旧配置一起退出。
- **识别文本**通过 Sakura 宿主的 `sakura.host.conversation` 发进当前会话——和你在输入框打字一样会进入 Sakura 自己的聊天时间线，并交给 Sakura 所配置的模型服务；后续如何保存、朗读由 Sakura 和它的模型设置决定。
- 插件日志只记录识别字数、耗时和错误码，不记录你说的话；设置页里的「最近一次识别」只是内存里的最后一次结果，重启插件就清空。插件没有单独的数据文件。
- 说话键通过 Windows 的 `GetAsyncKeyState` **观察**全局按键状态，不会拦截按键。因此 F9 同时也会传给当前窗口；请选一个不常用的键，避免和其他软件冲突。插件没有使用键盘钩子，也不会屏蔽系统按键。

## 没有做什么（与 Coopanion 的差距）

- 没有「持续收音 / 全时监听」模式。本插件只在按住或点按切换时打开麦克风；它不会听到你之后的闲聊。
- 没有唤醒词、没有回声消除 / 降噪（只有 Silero VAD 的说话门槛过滤），所以不建议在免提扬声器上和 Sakura 同时说话。
- 不能打断 Sakura 正在生成的回答或正在播放的语音；Sakura 忙时只会提示稍后。
- 不支持把原始录音投递给多模态模型；必须先本地转成文字。
- 只有 Windows 的全局按键和提示音；非 Windows 上状态会显示不支持。
- 没有手机端或设置页之外的自定义界面；设置和状态使用 Sakura 插件设置页。

## 开发与测试

- `plugin.py`：Sakura Plugin API v4 入口。注册设置、把识别文本交给 `sakura.host.conversation`，并等待回答完成。
- `reply_phrasing.py`：把最终回复按句分组为适合语音流水线的段（保持译文对齐，只给第一段保留表现控制），并对中性句做保守的情绪语气提示；由 `plugin.py` 注册为 `chat.before_commit` 钩子。
- `voice_runtime.py`：状态机。负责热键 → 录音 → 本地识别 → 发送的切换、并发与清理；工作进程和热键监听通过工厂函数注入，便于测试。
- `voice_engine.py`：配置校验、说话键解析、全局按键轮询、`sounddevice` 录音、模型发现、Silero VAD 分段和 SenseVoice 识别。
- `voice_worker.py` + `voice_worker_client.py`：独立的语音工作进程及 JSON 行协议客户端。它负责打开麦克风、加载 `numpy` / `sounddevice` / `sherpa-onnx` 和做本地识别；插件进程只做热键、状态与 Sakura 对话交接，不直接导入原生音频或 ONNX 库。这样既让插件宿主保持轻量，也避免把音频/ONNX 的加载放进与宿主插件 RPC 线程相同的进程里。
- `tests/`：39 个用例（纯逻辑、回复分段、情绪语气提示、状态机 + 真实 SenseVoice 识别 + 独立工作进程识别）。使用 Sakura 的 Python（或任何能导入依赖的 Python 3.12）运行：

```powershell
# 在插件依赖已经装好的环境里（比如 Sakura 的插件依赖目录在 sys.path 中）：
python -m unittest discover -s tests -v

# 想跑真实识别用例：把它指向 SenseVoice 模型目录
$env:SAKURA_PTT_TEST_MODEL_DIR = '<Sakura 安装目录>\data\plugins\sakura.asr.sensevoice\models\sensevoice-2024-07-17-int8-silero-9e2449e1'
python -m unittest discover -s tests -v
```

`tests/fixtures/tts-test-16k.wav` 是用 edge-tts 合成的中文测试语音：「你好 Sakura，这是一次语音按键测试。明天天气怎么样？」；只用于验证本地识别，不包含任何用户录音。没有设置模型环境变量时，真实识别用例会自动跳过。

当前测试结果：**39 个用例，36 个通过，3 个需要真实模型目录的用例在未配置 `SAKURA_PTT_TEST_MODEL_DIR` 时自动跳过**（配置校验、热键解析与边沿检测、模型自动发现、按住/点按两种流程、上一轮未结束时忽略新的按键、短录音与静音不发送、空识别结果、Sakura 正忙时的提示与恢复、关闭后停止监听、真实 SenseVoice 中文识别与纯静音返回空、通过独立工作进程把测试语音识别成「语音按键」「天气」等）。

### 已验证的运行环境

- Windows 11、Sakura 1.4.0（Plugin API 4）。
- 插件可加载，设置页显示 **就绪** 和可用输入设备；按住说话键 → 本地 SenseVoice 识别 → 发送给 Sakura → 接收回答的完整链路已实际使用。
- 语音回复由 Sakura 已配置的角色语音（如 SakuraTTS）朗读，本插件不再合成第二路语音。
- 未验证的系统/环境见上文「没有做什么」。

## 许可与致谢

- 本插件代码：MIT。
- 交互设计借鉴：[Pal-AI-Lab/Coopanion](https://github.com/Pal-AI-Lab/Coopanion) 的公开文档（全局说话键、按住说话、说话门槛等）；未复制其源码。Coopanion 本身为 AGPL-3.0。
- 语音识别使用 [sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx)（Apache-2.0）和 SenseVoiceSmall 模型；录音回调用 [python-sounddevice](https://github.com/spatialaudio/python-sounddevice)（MIT）。模型与依赖的许可见各自项目。
- VAD 分段后合并短停顿的做法参考了 Sakura 自带 SenseVoice 插件（MIT）的实现思路。
