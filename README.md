# Music Score Maker

[![CI/CD](https://github.com/Ksan260307/MusicScoreMaker/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/Ksan260307/MusicScoreMaker/actions/workflows/ci-cd.yml)
[デモの楽譜（GitHub Pages）](https://ksan260307.github.io/MusicScoreMaker/)

音楽を解析して楽譜を作るアプリです。音声ファイル・動画ファイル・MIDI・URL（YouTube など）を取り込み、
テンポ・拍子・調・コード進行と各パート（メロディ・ベース・伴奏・ドラム）の音符を解析します。
解析結果をもとに、五線譜・ギター TAB・ウクレレ TAB・ベース TAB などのパートを自由に構成できます。

> **現在のフェーズ: 解析エンジン ＋ 楽譜生成（MusicXML / TAB / 難易度 1〜5）＋ Claude による解析の手直しとアレンジ ＋ Web UI（楽譜の編集・印刷）＋ CI/CD（[GitHub Actions・Pages](#cicdgithub-actions)）**
> ブラウザで使う場合は `msm serve`（[Web UI](#web-ui)）、コマンドラインでは `msm analyze / score / arrange` を使います。

## できること（解析エンジン）

| 項目 | 内容 |
| --- | --- |
| 入力 | WAV / FLAC / OGG / MP3 / M4A / AAC / 動画（MP4 など・ffmpeg 同梱）/ MIDI / URL（yt-dlp） |
| 音源分離 | Demucs（任意・高精度: ボーカル / ベース / ドラム / その他）または内蔵の簡易分離（HPSS） |
| リズム | テンポ（テンポ変化に追従）、拍・小節線、拍子（2/4・3/4・4/4・6/8・12/8 を自動判定、その他は指定可能）、スウィング |
| 調・コード | 24 調、コード（三和音・セブンス・6th・sus・add9・dim・aug・分数コード）、拍に同期したコード譜 |
| 採譜 | メロディ・ベース（単音）、伴奏（和音）、ドラム（キック・スネア・ハイハット・オープン・クラッシュ・ライド・タム。実演奏データで学習した判定モデル） |
| 量子化 | 16 分音符グリッド・3 連符／2 連符の自動判定・スウィングの記譜・テンポ変化への追従 |
| パート提案 | 解析結果から「ボーカル五線譜」「ベース 五線譜＋TAB」「ピアノ大譜表」「ドラム譜」「コード譜」などを提案 |
| 楽器 | ピアノ・ボーカル・ギター（8 種のチューニング）・ベース 4/5 弦・ウクレレ（High G / Low G）・バリトンウクレレ・バイオリン・チェロ・フルート・クラリネット・サックス・トランペット・ドラム |

## できること（楽譜生成）

| 項目 | 内容 |
| --- | --- |
| 出力 | MusicXML 4.0（`.musicxml` / 圧縮 `.mxl`）、MIDI、JSON（`msm-score/1`） |
| 記譜 | 五線譜、TAB 譜、五線譜＋TAB 譜、ピアノ大譜表、ドラム譜、コード譜（スラッシュ＋コードネーム＋ダイアグラム）、ソロギター |
| ソロギター | メロディ・ベース・コードの音を 1 本のアコースティックギターにまとめた五線譜（メロディは符尾上・伴奏は符尾下）＋TAB。[下の説明](#ソロギター) |
| リズム表記 | 拍・小節の区切りに沿った音価の分割とタイ、3 連符、連桁、休符の整理、複合拍子（6/8・12/8）、スウィング表記 |
| 音名 | 調号とコードに合わせた臨時記号（C# / D♭ の書き分け）、移調楽器（B♭ クラリネット・トランペット、E♭ アルト、テナー） |
| TAB | 手の位置を考慮した運指（Viterbi）、カポ、変則チューニング、演奏できない音の自動整理 |
| コード | ギター・ウクレレの定番フォームの表、セーハ、弾きやすいカポ位置の提案 |
| 難易度 | 5 = 演奏どおり、4 = 連符を整理、3 = 8 分音符まで、2 = 4 分音符＋ブロックコード、1 = 2 分音符・ルート音・基本ビート |
| 移調 | 全体の移調、パートごとのオクターブ・移調 |

## できること（Claude による手直しとアレンジ）

Claude は、**Claude へのログイン**（Claude Code のサインイン。利用分はお使いの Claude のプランに含まれます）で使います。
API キーで使うこともできます（[セットアップ](#claude-を使う準備)）。

| 項目 | 内容 |
| --- | --- |
| 解析の手直し | 解析が終わると、Claude が調・コード・音符の明らかな誤り（1 オクターブずれた音、ベースと合わないコードなど）を見直して直します（既定でオン、解析ごとに切り替え可）。何をなぜ直したかを一覧で示し、手直し前の解析にいつでも戻せます |
| 手直しの安全策 | 実在する音・コードに対する、確かめられる指示だけを適用します（存在しない音、1 オクターブを超える変更、読めないコード名は適用しません）。Claude を使えないとき・失敗したときは元の解析のまま進みます |
| 依頼 | 自由な要望（「しっとりしたピアノソロに」など）、使う楽器、スタイル、難易度 1〜5、編曲する小節数 |
| 編曲 | 楽器ごとのパート（メロディ・ベース・伴奏・ドラム・コード譜）、リハーモナイズ、調・拍子・テンポの変更 |
| 楽譜 | 編曲した音符をそのまま記譜（簡略化しない）。TAB の運指・カポ・コードフォーム・移調楽器の記譜は自動 |
| チェック | 音域外の音、同時発音数、小節番号、読めない音符を検出し、Claude に 1 回まで直してもらう（`--max-repairs`） |
| 保存 | 編曲データ（`*.arrangement.json`）を保存。API を呼ばずに楽譜だけ作り直せる |
| モデル | `claude-opus-5-5`（既定。`--model` で変更可）、structured outputs で形式を保証 |

Claude には、解析結果の要約（曲名、調、拍子、テンポ、コード進行、各パートの音符）と依頼内容だけを送ります。
ファイルのパスや音声そのものは送りません。アレンジで送る内容は `--show-prompt` で確認できます。
ログインで使うときは、空の一時フォルダで、ツールも MCP サーバーも使わない 1 回きりのセッションとして
Claude Code を動かします（会話は保存しません）。

## できること（Web UI）

| 項目 | 内容 |
| --- | --- |
| 読み込み | ファイルのドラッグ＆ドロップ（音声・動画・MIDI）、URL、保存した解析結果・編曲の JSON。進捗表示と中止 |
| 再生中の音 | YouTube を画面内で再生して、または別のタブで再生している音を取り込んで解析（ダウンロードはしない） |
| 解析結果 | 調（候補・確からしさ）、テンポ、拍子、小節数、小節ごとのコード進行、トラック一覧、注意事項 |
| Claude の手直し | 解析後に Claude が見直した内容（直した点・直さなかった点と理由）の一覧と、手直し前の解析に戻すボタン |
| 楽譜の編集 | 「楽譜を編集」のピアノロールで、音符のドラッグ（移動・長さ）、追加・削除、音高・TAB のフレット・声部の変更、コード・調の変更、範囲の移調、テンポ・曲名の変更。取り消し・やり直し。編集は操作の記録として楽譜の JSON（`edits`）に保存され、`msm score --edits` でも適用できます |
| 印刷 | 用紙（A4 縦・横 / A3 / レター）と倍率を選んで楽譜を印刷（ブラウザの印刷から PDF にも保存可） |
| 楽譜の設定 | パートごとに 元のトラック・楽器・記譜法・難易度・チューニング・カポ・オクターブ・移調。パートの追加・削除 |
| 楽譜 | ブラウザでプレビュー（OpenSheetMusicDisplay）、MusicXML / MXL / MIDI / JSON のダウンロード |
| 再生 | 楽譜の MIDI をその場で再生（ブラウザ内の音源で合成。速さ・音量・パートごとの消音・シーク）。再生に合わせて楽譜の上をカーソルが進み、画面も追いかける。読み込む前の MIDI ファイルの試聴も |
| アレンジ | 指示・楽器・スタイル・難易度・小節数を選んで Claude に依頼。送信内容のプレビュー、料金の確認、使用トークン数の表示 |
| 履歴 | サーバーを動かしている間のジョブ一覧（再表示・削除） |

## セットアップ（Windows / PowerShell）

Python 3.10 以上が必要です。Web UI を使う場合は `fastapi`・`uvicorn`・`python-multipart`
（下の requirements-optional.txt に含まれます）も入れてください。

```powershell
python -m venv .venv
```

```powershell
.venv\Scripts\python -m pip install -r requirements.txt
```

```powershell
.venv\Scripts\python -m pip install --no-deps basic-pitch==0.4.0
```

`basic-pitch` は多声採譜の学習済みモデル（ONNX）を使うために入れます。`--no-deps` を付けると TensorFlow などの
重い依存を入れずに済みます（入れなくても内蔵エンジンで動作しますが、精度が下がります）。

任意: 高精度な音源分離（Demucs）。初回の解析時に学習済み重み（約 80 MB）を Meta のサーバーから自動ダウンロードします。

```powershell
.venv\Scripts\python -m pip install -r requirements-optional.txt
```

### Claude を使う準備

解析の手直しとアレンジは、既定では **Claude へのログイン**で動きます。Claude Code をインストールして
サインインしておきます（Claude のデスクトップアプリに含まれる Claude Code も自動で見つけます）。

```powershell
claude auth login
```

利用分はお使いの Claude のプランの利用枠に含まれます。API キーの環境変数が設定されていても、ログインの方を
使います（Claude Code には API キーを渡しません）。`claude` が PATH にない場所にある場合は、環境変数
`MSM_CLAUDE_CLI` にその場所を指定します。サインインの状態は確認しますが、アカウントの情報は読みません。

**API キーで使う場合**（任意）: `anthropic` パッケージ（上の requirements-optional.txt に含まれます）を入れ、
Anthropic Console（platform.claude.com）で作成した API キーをそのターミナルだけの環境変数に設定して、
使い方を `api` に切り替えます（キーをファイルやリポジトリに書かないでください）。API の利用料金は Console の組織に請求されます。

```powershell
$env:ANTHROPIC_API_KEY = "<あなたの API キー>"
```

```powershell
$env:MSM_CLAUDE_BACKEND = "api"
```

`MSM_CLAUDE_BACKEND` は `login`（既定）/ `api` / `off`（Claude を使わない）です。コマンドラインでは
`--claude-backend login|api` でも切り替えられます。

## 使い方

コマンドライン:

```powershell
.venv\Scripts\python -m msm analyze song.mp3 -o song.analysis.json
```

主なオプション: `--separation auto|demucs|builtin|none`、`--key Am`、`--time-signature 6/8`、`--bpm 120`、
`--offset 30 --duration 60`（一部分だけ解析）、`--no-drums`、`--no-claude`（Claude による手直しをしない）、
`--claude-backend login|api`。

解析の後、Claude が使えれば（[準備](#claude-を使う準備)）解析結果を見直して直し、直した内容を表示します。
直した内容は解析結果 JSON の `refinement` に記録されます。Claude にログインしていないなどで使えないときは、
その旨を表示して元の解析のまま保存します。

Python から:

```python
from msm.analysis.pipeline import AnalysisOptions, analyze

res = analyze("song.mp3", AnalysisOptions(separation="auto"),
              progress=lambda msg, frac: print(f"{frac:4.0%} {msg}"))
print(res.tempo, res.time_signature, res.key.japanese_name)
print([c.label(res.key) for c in res.chord_chart])
for s in res.part_suggestions():
    print(s.part.name, s.part.instrument, s.part.notation, s.recommended)
res.save("song.analysis.json")
```

解析結果（`msm-analysis/1` 形式の JSON）には、拍グリッド、コード、各トラックの音符（秒）と量子化済み音符
（1 拍 = 12 tick）、パート提案が入ります。

楽譜の作成（解析結果 JSON、または音声・MIDI・URL から直接）:

```powershell
.venv\Scripts\python -m msm score song.analysis.json -o song.musicxml --difficulty 3
```

```powershell
.venv\Scripts\python -m msm score song.analysis.json --list-parts
```

```powershell
.venv\Scripts\python -m msm score song.mp3 -o song.mxl --parts p1,p4 --part "source=chords,instrument=ukulele" --midi song.mid
```

`--part` には `source`（トラック名または `chords`）・`instrument`・`notation`（staff / tab / staff_tab / grand /
percussion / chords / solo）・`difficulty`・`capo`・`tuning`・`octave`・`transpose`・`name`、ソロギターでは
`lower`（ベースにするトラック）を指定できます。出力した MusicXML は MuseScore などの楽譜ソフトで開けます。

ソロギター（メロディ `vocals` とベース `bass` を 1 本のギターに）:

```powershell
.venv\Scripts\python -m msm score song.analysis.json -o solo.musicxml --parts none --part "source=vocals,instrument=guitar,notation=solo,lower=bass,difficulty=3"
```

### ソロギター

メロディを一番上に置き、その下にベースとコードの音を加えて、1 本のアコースティックギターで弾ける譜面にします
（パートの提案の「ソロギター」、または記譜法 `solo`）。五線譜ではメロディを符尾上、ベースとコードの音を符尾下の
2 声で書き、TAB 譜を添えます。

| 難易度 | メロディ | ベース | コードの音 |
| --- | --- | --- | --- |
| 1 | 2 分音符まで | コードのルートを小節・コードごとに 1 回 | なし |
| 2 | 4 分音符まで | ルートを半小節ごと | なし |
| 3 | 8 分音符まで | ルートを拍ごと（ベースのパートがあればそれを 4 分音符に） | コードが変わるところに 1 音 |
| 4 | 連符を整理 | ルートと 5 度の交互（ベースのパートがあればそれを 8 分音符に） | 強拍に 1 音 |
| 5 | 演奏どおり | ルートと 5 度の交互（ベースのパートがあれば演奏どおり） | ベースの音ごとに 2 音 |

- メロディは難易度に合った高さ（難易度 1〜3 はおおむねローポジションで弾ける音域）へオクターブ単位で移します。
  パートのオクターブ設定で、そこからさらに上下できます。
- 運指はメロディ・ベース・コードの音をまとめて計算します。前から鳴っている音も押さえたまま弾けるか
  （弦が重ならないか、指が届くか）を確かめ、無理な音は早めに離し、それでも弾けない音はコードの音・ベース・
  メロディの順に省きます（ベースはオクターブ上で弾けるならそうします）。
- ベースは解析したベースのパート（`lower_source`）、なければコード進行のルート音から作ります。
  どちらもなければメロディだけになります。カポ・変則チューニングにも対応します。

Claude によるアレンジ（解析結果 JSON、または音声・MIDI・URL から直接）:

```powershell
.venv\Scripts\python -m msm arrange song.analysis.json -i "しっとりしたピアノソロに" --instrument piano --difficulty 2
```

```powershell
.venv\Scripts\python -m msm arrange song.analysis.json --instrument guitar --instrument bass --instrument drums --style "ボサノバ" -o bossa.musicxml
```

`song.arranged.musicxml`（楽譜）と `song.arrangement.json`（編曲データ）ができます。編曲データからは、
API を呼ばずに楽譜だけを作り直せます（曲名・移調・コード表示などを変えるとき）:

```powershell
.venv\Scripts\python -m msm arrange song.arrangement.json -o song.mxl --transpose -2
```

主なオプション: `--style`、`--max-measures 16`（最初の 16 小節だけ。長い曲の試し書きに）、`--show-prompt`
（Claude に送る内容を表示して終了。API は呼びません）、`--effort low|medium|high|xhigh|max`（既定 high）、
`--model`、`--max-repairs`、`--arranger`（楽譜の編曲者表記、既定 Claude）。
1 回の編曲で Claude の出力は数千〜数万トークン程度です（終了時に使用トークン数を表示します）。

Python から:

```python
from msm.arrange import ArrangeRequest, arrange
from msm.score import ScoreOptions, build_score, write_musicxml

out = arrange(res, ArrangeRequest(instruction="ジャズ風に", instruments=["piano", "alto_sax"], difficulty=3))
print(out.arrangement.title, out.arrangement.summary, out.warnings, out.usage)
write_musicxml(build_score(out.result, out.parts, ScoreOptions(arranger="Claude")), "jazz.musicxml")
out.arrangement.save("jazz.arrangement.json")
```

編曲データ（`msm-arrangement/1`）は小節ごとの短いテキストで音符を書きます（例: `"0:E4:1 1:D4:0.5 1.5:C4:0.5"`
= 開始（4 分音符いくつ目か）:音高:長さ、ドラムは `"0:kick+hihat 1:snare+hihat"`）。手で直してから楽譜を作り直すこともできます。

## Web UI

```powershell
.venv\Scripts\python -m msm serve --open
```

ブラウザで `http://127.0.0.1:8000/` が開きます（`--open` なしなら手で開いてください）。終了は Ctrl+C です。

1. 「音源を読み込む」でファイルをドロップするか URL を入力し、「解析を開始」
   （YouTube などで再生している音は「再生中の音」タブ。[下の説明](#再生中の音を解析するyoutube-など)を参照）。
   「解析後に Claude で手直しする」（既定でオン）を外すと、Claude を呼ばずに解析だけを行います。
2. 解析が終わると、おすすめのパート構成で楽譜が自動で作られ、下にプレビューが表示されます。
   Claude が手直しした場合は、直した内容が解析結果の下に表示されます（「手直し前の解析に戻す」で元に戻せます）。
3. 「楽譜の設定」で楽器・記譜法・難易度などを変えて「楽譜を作成」。MusicXML などをダウンロードできます。
   ソロギターは「すべての候補を表示」から「ソロギター」にチェックを入れるか、ギターの記譜法で「ソロギター」を
   選びます（ベースにするパートも選べます）。
4. 楽譜の上の「再生」で MIDI をその場で鳴らせます。カーソルが楽譜の上を進み、画面も追いかけます
   （「楽譜を追う」で切り替え）。速さ（50〜125%）・音量・パートごとの消音も変えられます。
5. 「✎ 楽譜を編集」で、解析で間違えた音符やコードを手で直せます。直した楽譜はそのままダウンロード・再生・印刷できます。
6. 「🖨 印刷」で用紙と倍率を選んで印刷します（ブラウザの印刷画面から PDF にも保存できます）。
7. 「Claude でアレンジ」で指示を書いて依頼すると、編曲した楽譜ができます（Claude を呼ぶ前に確認します）。

再生の音はブラウザ内で合成します（ギター・ベースはカープラス・ストロング法、ピアノは倍音の合成、
声・弦・管楽器はフィルターをかけた発振器、ドラムはノイズと音程の下がる正弦波）。音源ファイルの
ダウンロードはありません。MIDI ファイルを読み込み欄で選ぶと、解析する前にその場で試聴できます
（試聴のためにアップロードはしません）。

主なオプション: `--port 8000`、`--data-dir`（アップロードと楽譜の置き場所。既定は一時フォルダの `msm-web`）、
`--workers`（同時に動かす解析の数、既定 1）、`--max-upload-mb`（既定 300）、`--no-preview`、`--no-youtube`。

### 再生中の音を解析する（YouTube など）

「音源を読み込む」の「再生中の音」タブでは、ブラウザで**再生している音を取り込んで**解析します。
音源ファイルはダウンロードしません。

- **YouTube**: URL を入れると、その動画が YouTube の公式の埋め込みプレーヤー（youtube-nocookie.com）で画面内に表示されます。
  「取り込みを開始」を押し、共有の確認で「このタブ」と「タブの音声も共有する」を選ぶと、動画が最初から再生され、
  再生している間の音だけを取り込みます。一時停止・読み込み中は取り込みも止まり、動画が終わると自動で解析を始めます。
  曲名は動画のタイトルが入ります（変更できます）。埋め込みが許可されていない動画は、YouTube で開いて次の方法で取り込みます。
- **別のタブ・ほかのサイト**: URL 欄を空のまま「取り込みを開始」を押し、曲を再生しているタブを選んで
  「タブの音声も共有する」をオンにします。曲が終わったら「停止して解析」を押します。
- 取り込みは最長 15 分です。曲の前後の無音は自動で取り除きます。取り込んだ音は解析が終わるとサーバーから削除され、
  画面からも保存・ダウンロードはできません（解析結果と楽譜だけが残ります）。
- パソコンの **Chrome / Edge** で、`http://127.0.0.1` か `http://localhost` で開いたときに使えます（ブラウザの制限）。
  Firefox と Safari はタブの音声を取り込めません。著作権保護（DRM）のかかった音は取り込めません。
- 画面内で YouTube を再生するとき、ブラウザは YouTube のサーバーに接続します。使わない場合は `--no-youtube` で
  起動すると、YouTube のプレーヤーを読み込まなくなります（別のタブの音の取り込みは使えます）。
- YouTube の利用規約は、YouTube が用意した方法以外でのコンテンツの複製を制限しています。再生中の音の取り込みも
  一時的な複製にあたるため、権利を持っている曲、利用が許可された曲で使い、取り込んだ音や作った楽譜を配布しないでください。

- **この PC からだけ使えます。** 既定では 127.0.0.1 で待ち受け、他のサイトの Host 名で来たリクエスト
  （DNS リバインディング）や、画面以外から送られた操作（`X-MSM-Client` ヘッダーのないリクエスト）を拒否します。
  `--host 0.0.0.0` で LAN に公開することもできますが、認証はないので信頼できるネットワークでだけ使い、
  他の端末から開くときの Host 名を `--allow-host` で指定してください。
- **楽譜プレビュー**は OpenSheetMusicDisplay 3.0.0 を CDN（cdn.jsdelivr.net）から読み込みます（改ざん検知の
  ハッシュ付き）。ブラウザがそのサーバーに接続するので、避けたい場合やオフラインでは `--no-preview` を付けて、
  ダウンロードした MusicXML を MuseScore などで開いてください。自前で配信する場合は `--osmd-url` で指定できます。
- **履歴はメモリ上にだけ**あり、サーバーを止めると消えます（次回の起動時にアップロードの残りも削除します）。
  必要な楽譜・解析結果・編曲データはダウンロードしておいてください。保存した JSON をドロップすれば再び開けます。
- Demucs が入っていて学習済み重みがまだ無い場合、音声を解析する前に、ダウンロードするか簡易分離で解析するかを確認します。
- Claude（手直し・アレンジ）は、サーバーを動かしている PC の Claude へのログイン（Claude Code）を使います
  （`MSM_CLAUDE_BACKEND=api` で起動すれば、そのターミナルの `ANTHROPIC_API_KEY`）。ログインの状態は画面に表示します。
  API キーやパスワードを画面に入力することはありません。

## テスト

合成音源（正解データが厳密に分かる曲）を使った、きめ細かいテストスイートがあります。

```powershell
.venv\Scripts\python -m pytest
```

```powershell
.venv\Scripts\python -m pytest -m "not slow"
```

| ファイル | 対象 |
| --- | --- |
| `test_theory.py` | 音名・調・コード記号の解析と表記、ダイアトニック、移調 |
| `test_model_grid.py` | 拍グリッド（秒⇔拍⇔tick、テンポ変化、複合拍子、小節） |
| `test_evaluation_synth.py` | 評価指標と合成音源ジェネレーター |
| `test_audio_io.py` | 音声・動画・MIDI の読み込み、URL 検証、ダウンロード（ローカルサーバー） |
| `test_features_rhythm.py` | テンポ・拍・拍子・小節線（19 シナリオ、小節の途中から始まる抜粋） |
| `test_tonal.py` | 24 調すべての調判定、19 のコード進行、分数コード |
| `test_transcribe.py` | 音色別のメロディ・ベース・伴奏の採譜、ゴースト倍音除去 |
| `test_drums.py` | 楽器ごとの判定、同時打ち、強弱（ゴーストノート・アクセント）、各種グルーヴ、簡易分離、学習済みモデルとルール方式の切り替え |
| `test_separation.py` | 簡易分離の再構成誤差・帯域振り分け、方式の選択とフォールバック、Demucs |
| `test_quantize.py` | 16 分・3 連符・2 連符・スウィング・テンポ変化・音の整理・コード譜 |
| `test_instruments_parts.py` | 楽器カタログ、音域とオクターブ調整、パート設定の検証、パート提案 |
| `test_pipeline.py` | 解析全体（音声・MIDI・URL）、JSON 往復、進捗、オプション検証、エラー処理 |
| `test_score_notation.py` | 音価の分割・タイ・3 連符・連桁・休符・臨時記号・コードに合わせた音名 |
| `test_score_fretboard.py` | TAB の運指、ギター・ウクレレのコードフォーム（定番フォームとの一致）、カポ提案 |
| `test_score_difficulty.py` | 難易度 1〜5 の簡略化（メロディ・伴奏・ドラム・コード） |
| `test_score_build.py` | 楽譜の組み立てと MusicXML の往復検証（全記譜法 × 全難易度 × 8 拍子） |
| `test_score_solo.py` | ソロギター: 難易度ごとの密度、ベースとコードの音、運指（同時に鳴る音の弦・指の届く範囲）、メロディが常に最上声、MusicXML の往復、MIDI、パート設定 |
| `test_player_js.py` | ブラウザの MIDI プレーヤーの読み込み部（Node.js で実行。mido との突き合わせ、ランニングステータス・テンポ変化・不正なファイル）。Node.js がなければスキップ |
| `test_score_edit.py` | 楽譜の編集操作（音符の追加・移動・削除・長さ、和音・声部・左右の手、3 連符、TAB のフレットと弦の制約、ソロギター、ドラム、コード、調・曲名、範囲の移調）、不正な操作の拒否、MIDI への反映、ランダムな編集を続けても楽譜が壊れないこと |
| `test_editor_js.py` | ブラウザの楽譜エディタ（Node.js で実行。音価の候補・ローカルの即時反映）。Node.js がなければスキップ |
| `test_cli.py` | コマンドライン（analyze / score、`--edits`） |
| `test_arrange.py` | アレンジ: 小節テキストの読み書き、解析結果の要約、スキーマ、編曲のチェックと記譜、修正のやり取り、API エラー、`msm arrange` |
| `test_refine.py` | Claude の手直し: 調・コード・音符の修正の適用と却下、元の解析を変えないこと、ログイン方式（ダミーの Claude Code で引数・API キーを渡さないこと・エラー）、ログイン状態にアカウント情報を残さないこと、Web UI（手直しと元に戻す、オフ、失敗時）、`msm analyze` |
| `test_server.py` | Web UI の API: アップロード・URL・JSON の読み込み、再生中の音の取り込み（形式・動画 ID の検査、解析後の削除）、楽譜作成とダウンロード、楽譜の編集、印刷用の画面、アレンジ、ジョブの中止・削除、Host / ヘッダー / CSP の検査、`msm serve` |
| `test_pages.py` | GitHub Pages のサイト生成（デモ 1 曲を実際に解析）、wheel の中身の検査、ワークフローの設定 |

`slow` は時間のかかる E2E、`demucs` は Demucs 本体と学習済み重みが必要なテストです
（重みが未取得ならスキップされ、テストがダウンロードを行うことはありません）。
アレンジと手直しのテストは Claude の応答を模したダミーで動き、Claude は呼びません（テスト中は
`MSM_CLAUDE_BACKEND=off` になり、ログインしていても呼び出しません）。実際に Claude API を呼ぶテスト
（`network`、課金あり）は環境変数 `MSM_CLAUDE_LIVE=1` を設定したときだけ実行されます。
既知の制限は `xfail` として記録しているので、改善すると `XPASS` として現れます。

### 合成音源での精度（テストの合格基準より）

- 調: 24 調すべて正解
- コード: 19 進行の平均正解率 95% 以上（解析全体では約 99%）
- テンポ・拍子: 60〜180 BPM、3/4・6/8、テンポ変化、揺らぎ、前奏の無音を含む 19 シナリオ
- メロディ: 主要な音色で F 値 0.9 以上
- ドラム（ドラム単体の音源）: キック・スネア 1.0、ハイハット 0.95 以上

### 既知の制限

- 60 BPM 前後の曲は倍テンポ（120 BPM）と区別しにくいことがあります（`--bpm` で指定できます）。
  テンポの倍・半分の選び方は実録音に合わせて 120 BPM 寄りにしてあるため（速い曲を半分に読む誤りが減る代わりに）、
  85 BPM より遅いバラードは倍で読むことが以前より増えます。その場合も `--bpm`（画面では「テンポ（BPM の目安）」）で直せます。
- 拍子は、3 拍子・複合拍子の証拠がはっきりしないときは 4/4 にします（実録音ではほとんどが 4/4 のため）。
  アクセントの弱いワルツや 6/8 を 4/4 と読んだときは `--time-signature 3/4` などで指定してください。
- パターンの外でスネアと同時に 1 回だけ鳴るハイハットは、スネアのノイズと区別できないことがあります。
- 内蔵の簡易分離（Demucs なし）では、ベースとの混同を避けるためタムを検出しません。
- 鳴り続けるライドやシンバルの上に重なるハイハットは見落としやすく、808 系の長く伸びるキックが速く連続すると一部を取りこぼします。
- オルガンなど倍音の強い音色では、オクターブ上の音を拾うことがあります。

## 実データでの評価（bench/）

合成音源のテストに加えて、クリエイティブ・コモンズで公開されている研究用データセットの
739 件（各 60 秒）で、解析と楽譜生成をまとめて評価しています。

| データセット | 件数 | 内容 | 正解データ |
| --- | --- | --- | --- |
| [GuitarSet](https://zenodo.org/records/3371780) | 360 | アコースティックギター（伴奏 180・ソロ 180、6 奏者 × 5 ジャンル） | 弦ごとの音符・コード・拍・テンポ・調 |
| [BabySlakh](https://zenodo.org/records/4603870) | 59 | 合成バンド曲 20 曲（各曲から最大 3 か所） | 全パートの MIDI（ベース・ドラムなど） |
| [Groove MIDI Dataset](https://magenta.tensorflow.org/datasets/groove) | 220 | 電子ドラムの生演奏（10 奏者・17 ジャンル） | 打点（MIDI）・テンポ |
| [MAESTRO](https://magenta.tensorflow.org/datasets/maestro) | 100 | ピアノの演奏（国際ピアノコンクールの録音） | 音符（MIDI） |

このほか、動画サイトから取り込んだ音源での精度を測るために、GuitarSet・BabySlakh・Groove の 100 件から「取り込み音源相当」のコピーを作れます
（`bench/make_ytlike.py`。動画サイトの音声と同じ Opus 圧縮に、小音量・音割れ・雑音・曲頭の環境音・高域カット・残響・電源ハムの
いずれかを加えたもの。正解は元の音源のものを使います）。著作権のある動画を取得せずに評価するためのものです。

BabySlakh のメタデータ読み込みに PyYAML を使います（評価用のみ）。

```powershell
.venv\Scripts\python -m pip install pyyaml
```

```powershell
.venv\Scripts\python -I bench/fetch_datasets.py guitarset
```

```powershell
.venv\Scripts\python -I bench/fetch_datasets.py groove --tracks 220
```

```powershell
.venv\Scripts\python -I bench/fetch_datasets.py maestro --tracks 100
```

MAESTRO は ZIP 全体（約 100 GB）を落とさず、選んだ曲の先頭 60 秒に必要な部分だけを読みます（100 件で約 1.2 GB の通信、保存は約 160 MB）。

```powershell
.venv\Scripts\python -I bench/run_eval.py run --datasets guitarset --separation none --out data/eval/run --workers 2
```

```powershell
.venv\Scripts\python -I bench/run_eval.py report --out data/eval/run
```

取り込み音源相当のコピーを作って評価するときは次のとおりです（元のデータセットが要ります。分離は内蔵の簡易分離か分離なしで、Demucs は使いません）。

```powershell
.venv\Scripts\python -I bench/make_ytlike.py
```

```powershell
.venv\Scripts\python -I bench/run_eval.py run --datasets ytlike --out data/eval/yt --workers 2
```

```powershell
.venv\Scripts\python -I bench/run_eval.py compare --base data/eval/base/gm_builtin --after data/eval/run --match "drummer(1|5|9)_"
```

データと結果は `data/`（Git 管理外）に置かれます。`compare` は 2 回の評価を共通の項目で比べます。

解析の 1 段（`rhythm` テンポ・拍・拍子・小節頭 / `tonal` 調・コード / `drums` ドラム）だけを今のコードで再実行して
採点することもできます。保存済みの解析結果と分離のキャッシュを使うので、分離・採譜をやり直さず数十秒〜数分で済みます。

```powershell
.venv\Scripts\python -I bench/component_eval.py rhythm --run data/eval/run --separation none --save data/eval/c_rhythm.json
```

`--compare data/eval/c_rhythm.json` で、前回 `--save` した結果との差を表示します。
`bench/train_drum_model.py` はドラム判定モデルの学習スクリプトです（Groove の奏者 1・5・9 と
BabySlakh の Track 11〜20 は評価用に学習から外しています）。

### 結果（2026 年 12 月）

楽譜生成は 539 件 × 難易度 5・3・1 の 1,617 件、Demucs 分離の追加評価を含めて 1,869 件で、
MusicXML の構造エラーと往復（書き出し→読み戻し）の不一致は 0 件でした。

**GuitarSet（360 件・音源分離なし）**

| 指標 | 改修前 | 改修後 |
| --- | --- | --- |
| 音符 F 値（音高＋発音 ±50 ms） | 73.0% | 73.0% |
| TAB の弦一致（正解の音符から運指、難易度 5） | 57.6% | 67.4% |
| TAB の弦一致（音声から楽譜まで） | 51.6% | 58.0% |
| 楽譜生成の例外（/1,080）※ | 29 | 0 |
| 調（MIREX） / コード（伴奏 180 件, maj/min） | 65.3% / 63.3% | 65.2% / 63.4% |
| 拍 F 値 / 倍・半分テンポを許容 | 52.4% / 65.1% | 52.4% / 65.1% |

※ 10 件は難易度 3 の簡略化で音が最終小節をはみ出したもの、19 件はコードが 1 つも検出されないソロでコード譜を作ろうとしたもの。

同じ 60 件を Demucs で分離すると、音符 F 値は 73.1% → 77.8%（再現率 70.5% → 81.8%）、
TAB の弦一致（音声から）は 56.6% → 61.1% になりました。

**Groove MIDI Dataset（学習に使っていない奏者 1・5・9 の 62 件・内蔵の簡易分離）**

| 指標 | 改修前 | 改修後 |
| --- | --- | --- |
| ドラム（全打点）F 値 | 47.4% | 63.9% |
| キック | 87.1% | 90.8% |
| スネア | 24.0% | 70.1% |
| ハイハット | 30.7% | 68.7% |
| シンバル（クラッシュ・ライド） | 6.3% | 31.1% |
| 小節頭 F 値 | 17.7% | 26.7% |

Demucs で分離したドラムパートでは（同じ奏者の 13 件）、キック 39.3% → 93.1%、スネア 32.7% → 71.0%、
ハイハット 23.1% → 72.4%、タム 11.5% → 93.6%、シンバル 10.0% → 37.4% でした
（24 件全体の小節頭 F 値は 28.8% → 49.3%）。

**BabySlakh（学習に使っていない Track 11〜20 の 30 件・Demucs 分離）**

| 指標 | 改修前 | 改修後 |
| --- | --- | --- |
| スネア | 12.6% | 71.5% |
| ハイハット | 0.3% | 22.3% |
| シンバル | 0.0% | 13.0% |
| キック | 88.9% | 85.4% |
| コード（maj/min, 全 59 件） | 79.9% | 79.8% |
| ベース F 値（オクターブ補正, 全 59 件） | — | 56.0% |

評価から見えた主な改修:

- TAB の運指: 開放弦で手の位置がリセットされていた問題を修正し、難易度ごとの重みを GuitarSet に合わせて調整
- 難易度 3 の簡略化で音が最終小節をはみ出し、楽譜生成が失敗していた問題を修正
- コードが 1 つも検出されない曲ではコード譜を提案せず、単旋律から推定したコードしかない場合は「参考」扱いに変更
- ドラム判定を、手書きのルールから実演奏データで学習したモデル（numpy で動く小さなニューラルネット）に変更
  （ルール方式は `DrumParams(classifier="rules")` で引き続き使えます）
- 小節頭の推定に、ベースの小節単位の変化を手がかりに追加

改修前後で変わっていない弱点: ギター単独の音源のテンポ・拍（拍 F 値 52%）、伴奏のないソロでのコード推定、
BabySlakh の正解 MIDI と音源のオクターブのずれ（ベースは 1 オクターブ低く鳴る）による音符 F 値の低さ。

### 解析の改善（2026 年 12 月・2 回目）

解析を強くする改善案を 300 項目にまとめ、効果を計測できたものを実施しました（一覧と実施状況:
[docs/analysis-improvements.md](docs/analysis-improvements.md)）。GuitarSet 360 件を同じ条件でやり直した結果:

| 指標 | 改善前 | 改善後 |
| --- | --- | --- |
| テンポ一致（±4%） | 63.1% | 69.4% |
| 拍 F 値 / 小節頭 F 値 | 52.4% / 25.1% | 54.3% / 27.3% |
| 調（MIREX） | 65.2% | 70.0% |
| コード（maj/min, 360 件） | 38.5% | 39.2% |
| 音符 F 値（音高＋発音 ±50 ms） | 73.0% | 77.1% |
| TAB の弦一致（音声から楽譜まで） | 58.0% | 63.1% |
| 楽譜生成の例外・構造エラー・往復不一致（/1,080） | 0 | 0 |

- 分離しない音源（ソロギターなど）で、ベース音域の音を楽器のトラックから取り除いていた問題を修正（音符の再現率 71.3% → 82.1%）
- テンポの倍・半分の選び方を、実録音で当てはめた事前分布で決めるように変更（Groove でもテンポ 75.0% → 77.5%）
- 調の推定の 2 回目で、推定したコード進行の調らしさとメロディの音を使うように変更。音数の少ない演奏ではコードの切り替えを抑える
- 試して効果がなかったもの（拍を半拍ずらす補正、テンポ選択の追加特徴など）も、理由とともに一覧に記録しています

### 解析の改善（2026 年 12 月・3 回目）

拍子・小節頭・調・音符の取りこぼしと誤検出を、3 つのデータセットで確かめながら直しました（一覧の C10〜C12・C36・D36・E22・E41）。
解析から楽譜生成までを全件やり直した結果（GuitarSet は 2 回目の改善後との比較、Groove・BabySlakh は 2 回目の改善前との比較）:

| 指標 | GuitarSet（360） | Groove（120） | BabySlakh（59） |
| --- | --- | --- | --- |
| 拍子一致 | 80.3 → 96.1% | 87.5 → 93.3% | 86.4 → 89.8% |
| 小節頭 F 値 | 27.3 → 28.9% | 32.2 → 49.6% | 57.5 → 63.8% |
| 調（MIREX） | 70.0 → 69.8% | — | 77.3 → 79.8% |
| 音符 F 値（音高＋発音 ±50 ms） | 77.1 → 80.1% | — | 34.7 → 36.0% |
| 音符の適合率 / 再現率 | 74.2 / 82.1 → 81.7 / 80.1% | — | 41.3 / 31.1 → 45.9 / 30.7% |
| 楽譜生成の例外・構造エラー・往復不一致 | 0 / 1,080 | 0 / 360 | 0 / 177 |

- 拍子: 3 拍子・複合拍子に切り替える証拠の基準を厳しくした（合成曲の 3/4・6/8・12/8・9/8 は引き続き正解）
- 小節頭: 採譜・ドラム・コードの後に、キック・クラッシュ・低音・コードの切り替わりを手がかりに小節線を置き直す。
  重みは 2 つのデータセットで当てはめて残りの 1 つで確かめた（外したデータセットで +3〜4 ポイント）
- 音符: 和音のパートでは発音を検出していない音を拾わず、分離しない音源では音が鳴り続けているとみなす閾値を上げた
- 調: コード進行の調らしさの内訳の重みを見直した（調・コード段だけで GuitarSet +1.2、BabySlakh +0.8 ポイント）。
  ただし GuitarSet では音符の変更で調が −1.4 ポイント下がり、差し引き −0.2 ポイント。TAB の弦一致（音声から楽譜まで）も 63.1 → 62.9%
- 100% に届かない主な理由: 拍そのもの（拍 F 値 54〜73%）と、伴奏のないソロのコード（約 13%、鳴っていないコードの推定）。
  拍は学習済みの拍検出モデル（一覧の C06）が要ります

### 解析の改善（2026 年 12 月・4 回目）

動画サイトから取り込んだ音源での精度を、著作権のある動画を集めずに測れるようにしました。正解のある公開データ 100 件を
動画サイトの音声と同じ Opus で圧縮し、音割れ・雑音・曲頭の環境音などの傷を加えた「取り込み音源相当」のコピーです（一覧の A26）。
評価データも Groove を 220 件に増やし、ピアノの MAESTRO 100 件を加えました（A09・A27）。

いちばんの弱点だった拍は、拍の追跡を作り直しました（C38・C39）。裏拍を強く弾く箇所で拍が半拍ずれていかないよう追跡を硬くし、
細かい時間格子で追い、低音域を手がかりに加えています。硬い追跡に渡すテンポは自己相関で精密にし、だんだん速く・遅くなる曲はテンポ曲線で追います。
解析から楽譜生成までを全件やり直した結果（3 回目の改善後との比較）:

| 指標 | GuitarSet（360） | Groove（220） | BabySlakh（59） | 取り込み音源相当（100） |
| --- | --- | --- | --- | --- |
| 拍 F 値（±70 ms） | 54.4 → 70.2% | 69.0 → 76.0% | 73.3 → 72.9% | 61.1 → 72.1% |
| 小節頭 F 値 | 28.9 → 35.0% | 51.0 → 53.6% | 63.8 → 64.1% | 41.5 → 49.9% |
| テンポ一致（±4%） | 69.7 → 69.2% | 76.8 → 75.5% | 81.4 → 81.4% | 75.0 → 77.0% |
| 楽譜生成の例外・構造エラー・往復不一致 | 0 / 1,080 | 0 / 660 | 0 / 177 | 0 / 300 |

- 取り込み音源相当の 100 件はすべて解析でき、楽譜 300 件も例外・構造エラー・往復の不一致なしで作れました（MAESTRO を含む全データで 2,517 件、すべて 0 件）
- 取り込み音源相当のコピーと元の音源の差は、改善後は拍 F 値 −2.1、小節頭 −2.3、音符 −3.8 ポイント、テンポは差なし。
  曲頭に長い環境音や無音がある音源では、テンポの読み方が変わることがあります（`--bpm` で指定できます）
- テンポ一致は GuitarSet で 2 件、Groove で 3 件減りました。調・コードはほぼ同じです（GuitarSet の調 +0.3、BabySlakh のコード −0.3 ポイント）
- 100% に届かない主な理由: テンポの倍・半分・3:2 の選び方（テンポ一致 69〜81%）と、曲全体で裏拍を選ぶ誤り。
  学習済みの拍検出モデル（一覧の C06）が次の候補です

### 解析の改善（2026 年 12 月・5 回目）

ドラムのある曲で、遅い曲をテンポの倍で読む誤りを、採譜したスネアの位置から直すようにしました（一覧の C42）。
スネアが 4 拍に 1 回、いつも同じ位置にだけ来て、テンポが 150 BPM 以上なら、拍は八分音符とみて半分にします（テンポを指定したときは行いません）。
ドラムのあるデータで解析から楽譜生成までを全件やり直した結果（4 回目の改善後との比較）:

| 指標 | Groove（220） | BabySlakh（59） | 取り込み音源相当（100） |
| --- | --- | --- | --- |
| テンポ一致（±4%） | 75.5 → 81.4% | 81.4 → 84.7% | 77.0 → 78.0% |
| 拍 F 値（±70 ms） | 76.0 → 77.9% | 72.9 → 74.0% | 72.1 → 72.3% |
| 小節頭 F 値 | 53.6 → 54.9% | 64.1 → 66.4% | 49.9 → 50.2% |
| 楽譜生成の例外・構造エラー・往復不一致 | 0 / 660 | 0 / 177 | 0 / 300 |

ドラムのない GuitarSet・MAESTRO は変わりません。逆に、速い曲をテンポの半分で読む誤りをスネアの位置から直す方法は、
直る曲と同じかそれ以上の数の正しい曲を壊したため採用していません。

データセットの出典: GuitarSet（Xi et al., 2018）、BabySlakh（Manilow et al., Slakh の小規模版）、
Groove MIDI Dataset（Gillick et al., 2019, Google Magenta）。いずれも CC BY 4.0 です。
MAESTRO（Hawthorne et al., 2019, Google Magenta）は CC BY-NC-SA 4.0（非営利）で、手元での評価にだけ使い、このリポジトリには含めません。

## CI/CD（GitHub Actions）

`.github/workflows/ci-cd.yml` が、main への push・プルリクエスト・手動実行（Actions 画面の Run workflow）で動きます。

| ジョブ | 内容 |
| --- | --- |
| test | テストスイート全体を Ubuntu（Python 3.10 / 3.13）と Windows（Python 3.11）で実行。結果（JUnit XML）は成果物に保存 |
| package | sdist と wheel を作り、`scripts/check_wheel.py` で中身（画面のファイル・ドラム判定モデル・`msm` コマンド）を検査。wheel を別の仮想環境に入れて `msm` が起動することも確認 |
| site | `scripts/build_pages.py` で GitHub Pages のサイトを作成 |
| deploy | **main への push と手動実行のときだけ**、ほかのジョブがすべて成功したら Pages に公開 |

- CI では Demucs を入れず（学習済み重みのダウンロードなし）、Claude API も呼びません（`MSM_CLAUDE_LIVE` は設定しない）。
  API キーなどのシークレットは使っていません。
- プルリクエストではテスト・パッケージ・サイト作成まで行い、公開はしません。

### GitHub Pages のサイト

<https://ksan260307.github.io/MusicScoreMaker/> は、紹介ページとデモの楽譜です。デモの曲は `msm.synth` で合成した音源
（著作権の問題がない）で、公開のたびにその時点のコードで**音声として解析**し（内蔵の簡易分離）、楽譜にします。
楽譜は OpenSheetMusicDisplay で表示し、Web UI と同じプレーヤーで MIDI を再生できます（MusicXML / MIDI もダウンロード可）。
ポップスのデモにはソロギターの譜面もあります。
Pages は静的なサイトなので、自分の音源を解析するには手元で `msm serve` を使ってください。

手元でサイトを作って確認するには:

```powershell
.venv\Scripts\python scripts\build_pages.py --out _site
```

```powershell
.venv\Scripts\python -m http.server 8770 --bind 127.0.0.1 --directory _site
```

`--only pop` で 1 曲だけ作れます（デモは `pop` / `waltz` / `minor` / `compound`）。出力フォルダはこのスクリプトが
作ったもの（`.msm-pages` があるもの）か空のフォルダに限り、作り直します。ページのもとは `pages/` にあります。
リポジトリ設定の Pages の Source は「GitHub Actions」にしておきます。

## 著作権について

URL からの解析は、権利を持っている、または利用が許諾されている音源に限って行ってください。
動画共有サービスからのダウンロードは、各サービスの利用規約で制限されている場合があります。
作成した楽譜の利用についても、原曲の著作権に注意してください。
Claude による解析の手直し（既定でオン）と、`msm arrange`・Web UI のアレンジは、解析結果の要約（音符・コード・曲名）を
Anthropic の Claude に送ります（手直しは `--no-claude` または画面のチェックで止められます）。
送ってよい曲かどうかも同じように確認してください。編曲した楽譜も原曲の二次的著作物にあたります。

## 構成

```
msm/
  audio/      読み込み（io）、URL ダウンロード（fetch）、MIDI 読み込み（midi_io）
  analysis/   特徴量、リズム、調・コード、採譜、ドラム、音源分離、量子化、パート、パイプライン
    models/   学習済みのドラム判定モデル（JSON）
  theory.py   音名・調・コード・拍子
  model.py    データモデル（音符・ドラム・コード・トラック・量子化済み音符）
  instruments.py  楽器カタログ（音域・記譜・チューニング）
  synth.py    テスト用の合成音源ジェネレーター
  evaluation.py   評価指標
  cli.py      コマンドライン
  score/      楽譜生成（記譜・運指・難易度・ソロギター・MusicXML・MIDI・検証）
  arrange/    Claude によるアレンジと解析の手直し（小節テキスト、解析結果の要約、プロンプト、編曲データの検証、
              手直しの適用 refine、ログイン方式 login（Claude Code）と API 方式の呼び出し）
  server/     Web UI（FastAPI の API とジョブ管理、static/ に日本語の画面・MIDI プレーヤー player.js・楽譜エディタ editor.js）
tests/        テストスイート
bench/        実データでの評価（データセット取得・評価ハーネス・解析段ごとの再評価・ドラム判定モデルの学習）
docs/         解析の改善案 300 項目と実施状況（analysis-improvements.md）
pages/        GitHub Pages の紹介ページ（デモの楽譜は scripts/build_pages.py が作成）
scripts/      build_pages.py（Pages のサイト作成）、check_wheel.py（wheel の中身の検査）
.github/workflows/ci-cd.yml   CI/CD（テスト・パッケージ・Pages の公開）
```
