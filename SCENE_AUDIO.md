# 离线 WAV 场景声音候选

这个命令处理已有的真实场景录音，生成供人工听测的候选音频。处理在本机进行，推理时不联网。它尝试保留活动声并抑制语音，但可能漏掉语音、残留可辨认内容，也可能削弱或误删活动声。输出需要由人完整听取和判断，不能视为隐私保证。旧的实时麦克风功能是另一条独立流程。

## 使用现有本地环境

以下命令适用于已准备好本地资源的环境。全新检出的仓库请先执行“新建环境与资源”一节。命令在仓库根目录的 Windows PowerShell 中运行。已准备好的依赖位于 `.tools/auditory-v3/deps`，模型资源位于 `.tools/auditory-v3`。

```powershell
$env:PYTHONPATH = (Resolve-Path '.tools/auditory-v3/deps').Path
.\.venv\Scripts\python.exe -B -m kirigami_filters.scene_setup
.\.venv\Scripts\python.exe -B -m kirigami_filters.scene_audio input.wav output.wav
```

第一条 Python 命令只验证本地资源的哈希。第二条命令只写经过保护的单声道 16 kHz PCM16 WAV，不写原始音频副本或分离出的音轨。输入支持 8 kHz 至 192 kHz 的单声道或双声道 WAV，双声道会混合为单声道。输入不能含非有限值或超出归一化范围的浮点样本。输出只在峰值超过允许范围时衰减，不会为微弱声音自动增益。

输出文件必须是新的 `.wav` 路径，不能覆盖已有文件或输入。目标父目录不存在时会创建。处理整个目录时，使用输入目录和输出目录作为两个参数。程序只处理输入目录下的 WAV 文件，保留文件名，不递归子目录。所有目标文件均须不存在，程序先验证全部输入并计算全部结果，成功后才写出。写入中出错时会尝试删除本次已写出的文件。较长录音会分段处理，批量处理和较长录音需要更多时间与内存。

```powershell
.\.venv\Scripts\python.exe -B -m kirigami_filters.scene_audio input_folder output_folder
```

模型、语音检测器或依赖缺失，哈希不匹配，输入不符合要求，或者计算结果无效时，命令报错并停止，不会退回输出原始音频。默认使用六个 CPU 线程，可按需在运行前设置 `KIRIGAMI_SCENE_THREADS`，取值 1 至 64。语音检测可能漏检，也可能把活动声误判为语音而抑制。

## 新建环境与资源

全新检出后需要 Python 3.10，以及仓库中下文列出的源码文件。打开新的 PowerShell 窗口，在仓库根目录执行以下命令，创建独立环境并安装依赖。`.venv-scene` 和下载的本地资源已由仓库的 `.gitignore` 排除。安装和首次下载需要网络。以后验证资源和处理音频不需要网络。

```powershell
py -3.10 -m venv .venv-scene
.\.venv-scene\Scripts\python.exe -m pip install -r requirements-scene.txt
.\.venv-scene\Scripts\python.exe -B -m kirigami_filters.scene_setup --download
.\.venv-scene\Scripts\python.exe -B -m kirigami_filters.scene_setup
.\.venv-scene\Scripts\python.exe -B -m kirigami_filters.scene_audio input.wav output.wav
```

`--download` 只下载缺失的固定版本资源，并检查 SHA-256。已有资源若哈希错误会报错，不会自动覆盖。资源没有随源码提供时需要先下载或从可信本地副本准备。已核对的环境为 Windows、Python 3.10.11、PyTorch 2.2.0 CPU、NumPy 1.26.4 和 SciPy 1.10.1。其他固定依赖版本见 `requirements-scene.txt`。其他平台和设备的安装与运行情况需要自行验证。

运行离线命令需要 `requirements-scene.txt`，以及 `kirigami_filters/scene_audio.py`、`scene_setup.py`、`scene_guard.py` 和 `voice_guard.py`。本仓库使用 Python 命名空间包，因此这些目录不要求额外的 `__init__.py`。若使用下方听测工具，还需要 `experiments/tf_kirigami/hearing.py` 和 `hearing_template.html`。运行对应的合成数据单元测试还需要 `experiments/tf_kirigami/test_scene_audio.py`、`test_scene_guard.py` 和 `test_hearing.py`。模型、录音和测试数据不因列出这些源码而保证随 Git 提供。

## 本地听测表

可用自己的 PCM WAV 构建离线听测表。先创建 UTF-8 JSON 清单，路径相对清单所在目录。`id` 须非空且在清单内唯一，使用不透露答案的编号。`activity` 使用示例下列出的英文键之一，`none` 表示没有目标活动声。`reference` 保存原句供组织者事后核对，可为空字符串。示例文件名仅说明结构，需替换为实际存在的文件。

```json
{
  "version": "my-listening-set-1",
  "trials": [
    {
      "id": "sample-001",
      "path": "clips/sample-001.wav",
      "activity": "coughing",
      "reference": ""
    }
  ]
}
```

可选活动键为 `vacuum_cleaner`、`door_wood_knock`、`keyboard_typing`、`coughing`、`sneezing`、`washing_machine` 和 `none`。以下命令构建表单，并在收到听者导出的 JSON 后进行核对。

```powershell
.\.venv-scene\Scripts\python.exe -B -m experiments.tf_kirigami.hearing build --manifest manifest.json --out listening-private
.\.venv-scene\Scripts\python.exe -B -m experiments.tf_kirigami.hearing review --key listening-private/private-key.json --submission listener.json
```

`listening-private/blind.html` 包含嵌入的音频，可离线打开。只将该 HTML 交给听者，将 `private-key.json` 和原始清单留给组织者。输出目录中已有同名文件时构建会停止。核对结果包含听者填写的内容及原句，应按敏感信息保管。听测表和数目汇总辅助人工复核，不能替代对声音内容及测试集合的人工判断。

## 上游项目

- [Dynamic Band Splitting 官方源码](https://github.com/JusperLee/Dynamic-Band-Splitting)采用 Apache License 2.0，源码中的 `THIRD_PARTY.md` 列出了相关第三方许可。固定源码版本为 `ff526463a58ee0278e7bd05c4b8bce112b743e34`。
- [DBS-TIGER-DnR 模型](https://huggingface.co/JusperLee/DBS-TIGER-DnR)使用固定版本 `22da7d4cd3ea63f9365181008bff1c0d2ab6fb2b`。使用或分发模型前请查看模型页面及其许可说明。
- [Silero VAD](https://github.com/snakers4/silero-vad)采用 MIT License，固定源码版本为 `446da2ad95fc90d67a3b12e12ea3f5410b9b3ec4`。下载、使用或分发第三方代码及模型时应保留适用的许可和版权声明。
