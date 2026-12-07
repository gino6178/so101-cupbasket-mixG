# wx_run.ps1 — Windows 版 wx_run.sh（Isaac Lab 3.0 + IsaacLabTutorial，uv）
#
# 用法：
#   .\sim\wx_run.ps1 <mode> <tag> [KEY=VAL ...]
#
# mode：
#   dummy   建立 play 需要的空殼 PPO 檢查點（只需跑一次；1 個 iteration）
#   evalc   評估學生策略（WX_STUDENT，預設 checkpoints\g2.pt）
#   g2      evalc 的捷徑：直接套 README 第 5 節「60%」的整組參數（不用打一長串）
#   video   放大渲染 4 個環境的影片（預設跑學生策略）→ runs\vid_<tag>\
#   inputs  錄學生看到的輸入畫面 → runs\inp_<tag>\
#   rres    訓練：在凍結的學生（g2）上做殘差 PPO（配方同 train\rl\student\wx_rres.sh）→ IsaacLabTutorial\logs\rsl_rl\bitidy_cup_basket\
#   dagger  訓練：從老師線上蒸餾學生（WX_ITERS 個 iteration，預設 1500）→ runs\<tag>.pt
#   evala   評估老師（特權狀態）       evalb：老師只看粗略頂部位姿       evale：老師 + 學到的估測器
#   segdata / wsegdata    用老師跑模擬收頂部／腕部分割資料 → runs\segdata、runs\wsegdata
#   segtrain / wsegtrain  訓練頂部／腕部分割網路（WX_SEG_DIR、WX_SEG_EPOCHS=14）→ runs\<tag>.pt
# 老師預設用 checkpoints\teacher\bcx_e1A_r3.pt + cbres3b_700.pt（BITIDY_BCRNN=、BITIDY_RESIDUAL= 可改）
# 老師本身的訓練（BC-RNN、DAgger、殘差 PPO）在 train\train.ps1
#
# 輸出 log：runs\<mode>_<tag>.log；結果行以 SO101_EVAL_RESULT / BITIDY_EVAL_RESULT 開頭。
param(
    [Parameter(Mandatory = $true, Position = 0)][string]$Mode,
    [Parameter(Mandatory = $true, Position = 1)][string]$Tag,
    [Parameter(ValueFromRemainingArguments = $true)][string[]]$KV
)
$ErrorActionPreference = 'Stop'
# 在子行程裡跑：這支腳本會大量設定 $env:，直接在使用者的視窗跑的話，上一次的 BITIDY_SCRIPT 等等會殘留到下一次
if (-not $env:WX_CHILD) {
    $env:WX_CHILD = '1'
    # 優先用 pwsh 7：Windows PowerShell 5.1 在 2>&1 + Stop 下會把 uv 的 stderr 當錯誤中斷
    $exe = (Get-Process -Id $PID).Path; $pw = Get-Command pwsh -EA SilentlyContinue; if ($pw) { $exe = $pw.Source }
    try { & $exe -NoProfile -ExecutionPolicy Bypass -File $PSCommandPath $Mode $Tag @KV; $code = $LASTEXITCODE }
    finally { Remove-Item env:WX_CHILD -EA SilentlyContinue }
    exit $code
}

$Repo  = Split-Path -Parent $PSScriptRoot                      # D:\work\so101-cupbasket-handoff
$Lab   = if ($env:WX_LAB) { $env:WX_LAB } else { 'D:\work\IsaacLabTutorial' }
$Runs  = Join-Path $Repo 'runs'
$Ck    = Join-Path $Repo 'checkpoints'
New-Item -ItemType Directory -Force $Runs | Out-Null
if (-not $env:UV_CACHE_DIR) { $env:UV_CACHE_DIR = 'D:\uv_cache' }
$env:PYTHONUTF8 = '1'
$env:PYTHONNOUSERSITE = '1'
# 用 RTX 4080（nvidia-smi 0 號）；4080 SUPER 留給 DeskAgent，且在 PCIe Gen3 x4。WX_GPU=1 可改用 SUPER
$env:CUDA_DEVICE_ORDER = 'PCI_BUS_ID'
if (-not $env:CUDA_VISIBLE_DEVICES) { $env:CUDA_VISIBLE_DEVICES = $(if ($env:WX_GPU) { $env:WX_GPU } else { '0' }) }

# 腳本會切到 IsaacLabTutorial 執行，所以看起來像路徑的值先轉成絕對路徑（相對於呼叫時的目錄）
function ConvertTo-AbsVal([string]$v) {
    ($v -split ',' | ForEach-Object {
        if ($_ -and -not [IO.Path]::IsPathRooted($_) -and ($_ -match '[\\/]' -or $_ -match '\.(pt|npz|env)$')) {
            [IO.Path]::GetFullPath((Join-Path $PWD.Path $_)) } else { $_ } }) -join ','
}
function Set-KV([string[]]$pairs) {
    foreach ($kv in $pairs) {
        if (-not $kv) { continue }
        $i = $kv.IndexOf('=')
        if ($i -lt 1) { throw "參數要是 KEY=VAL：$kv" }
        $k = $kv.Substring(0, $i); $v = $kv.Substring($i + 1)
        if ($k -notmatch 'SCRIPT$|GLOB$') { $v = ConvertTo-AbsVal $v }
        Set-Item -Path "env:$k" -Value $v
    }
}
function Set-Default([string]$name, [string]$value) {
    if (-not (Test-Path "env:$name")) { Set-Item "env:$name" $value }
}

# 1) 場景幾何（cb3_geo.env），再套使用者的 KEY=VAL（使用者的優先）
Set-Default 'WX_ENVFILE' (Join-Path $PSScriptRoot 'cb3_geo.env')
Set-KV $KV
if ($env:WX_ENVFILE -and (Test-Path $env:WX_ENVFILE)) {
    Set-KV (Get-Content $env:WX_ENVFILE | Where-Object { $_ -match '^\s*[A-Za-z_]\w*=' })
    Set-KV $KV
}

# 2) 把 sim\bimanual 同步進 tutorial 套件（和 wx_run.sh 的 cp 一樣）
$Dst = Join-Path $Lab 'src\isaaclab_tutorial\tasks\bimanual'
New-Item -ItemType Directory -Force $Dst | Out-Null
Copy-Item (Join-Path $PSScriptRoot 'bimanual\*.py') $Dst -Force

# 老師（11/15 原作者補上 checkpoints\teacher）。wx_run.sh 原本預設 cbres2_400，train\README 說學生腳本預設用 cbres3b_700
Set-Default 'BITIDY_BCRNN' "$Ck\teacher\bcx_e1A_r3.pt"
Set-Default 'BITIDY_RESIDUAL' "$Ck\teacher\cbres3b_700.pt"

# 分割網路訓練不用模擬器：直接跑 wx_seg.py train
if ($Mode -in 'segtrain', 'wsegtrain') {
    $wrist = $Mode -eq 'wsegtrain'
    Set-Default 'WX_SEG_DIR' $(if ($wrist) { "$Runs\wsegdata" } else { "$Runs\segdata" })
    Set-Default 'WX_SEG_EPOCHS' '14'
    if ($wrist) { Set-Default 'WX_SEG_IN' '120x160'; Set-Default 'WX_SEG_GLOB' 'wseg_*.npz'; Set-Default 'WX_SEG_MBLUR' '1' }
    $Out = Join-Path $Runs "$Tag.pt"
    $Log = Join-Path $Runs "${Mode}_$Tag.log"
    "WX_RUN mode=$Mode tag=$Tag data=$env:WX_SEG_DIR out=$Out epochs=$env:WX_SEG_EPOCHS in=$env:WX_SEG_IN $(Get-Date -Format s)" | Set-Content $Log -Encoding utf8
    Write-Host "log: $Log"
    Push-Location $Lab
    try {
        & uv run --extra video python (Join-Path $Dst 'wx_seg.py') train $env:WX_SEG_DIR $Out $env:WX_SEG_EPOCHS 2>&1 | Tee-Object -FilePath $Log -Append
        "WX_EXIT=$LASTEXITCODE $(Get-Date -Format s)" | Add-Content $Log -Encoding utf8
    } finally { Pop-Location }
    return
}

# 3) WX_RRES 空殼：評估 g2（WX_RRES_SCALE=0）時 StudentResScript 仍會讀這個檔，但不參與決策
$Stub = Join-Path $Runs 'rres_stub.pt'
if (-not (Test-Path $Stub)) {
    Push-Location $Lab
    uv run --extra video python -c "import torch,sys; torch.save({'actor_state_dict':{'obs_normalizer._mean':torch.zeros(1),'obs_normalizer._std':torch.ones(1),'mlp.0.weight':torch.zeros(12,1),'mlp.0.bias':torch.zeros(12),'distribution.log_std_param':torch.zeros(12)}}, sys.argv[1])" $Stub
    Pop-Location
}

$Task = 'BiTidy-CupBasket-Wrist-SO101'
$Cb = 'wx_student.install_eval'
$N = $null; $Seed = $null; $Verb = 'play'; $Extra = @()

# README 第 5 節的真實設定（場景 + 感知 + 夾爪規則）。g2 模式全套；video / inputs / rres 加 WX_PRESET=g2 也會套用
$RealSet = @(
    'BITIDY_CB_PHYS=gains,joints,mass,mat', 'BITIDY_CB_OBJ_SEP=0.03', 'WX_REAL=1', 'WX_TOP_POSE=G',
    "WX_SEGNET=$Ck\segnet_G.pt", 'WX_TOP_Z_CUP=0.035', 'WX_TOP_Z_BOWL=0.03', 'WX_WRIST_OUT=320x240', 'WX_WAUG=0.5',
    'WX_TOPIMG=1', 'WX_TOPIMG_WH=320x180', 'WX_WFUSE=1', "WX_WSEGNET=$Ck\wsegnet1.pt", 'BITIDY_CB_DIAG=1',
    "WX_STUDENT=$Ck\g2.pt", 'WX_GRIP_BIAS=0.6', 'WX_REL_BIAS=0.6', 'WX_REL_NEAR=0.05,0.08', 'WX_REL_LATCH=1')
# 只用在評估（g2 模式）：64 回合（16 GB 的 4080 放不下 512 個帶相機的環境；要 512 回合就跑 8 個 seed）、seed 7、學生 + 0.35 手臂雜訊（殘差不用）
$EvalSet = @('WX_N=64', 'SEED=7', 'WX_EVALC_SCRIPT=wx_student:StudentResScript', "WX_RRES=$Stub",
    'WX_RRES_SCALE=0', 'WX_RRES_EVAL_STD=0.35,0')
function Use-Preset([string[]]$set) {
    foreach ($item in $set) { $k = $item.Split('=')[0]; if (-not ($KV | Where-Object { $_ -like "$k=*" })) { Set-KV @($item) } }
}
if ($Mode -eq 'g2') {
    Use-Preset ($RealSet + $EvalSet)
    $Mode = 'evalc'
} elseif ($env:WX_PRESET -eq 'g2') {
    Use-Preset $RealSet
}

switch ($Mode) {
    'dummy' {
        $Verb = 'train'; $Task = 'BiTidy-CupBasket-SO101'; $Cb = $null; $N = '16'; $Seed = '1'
        $Extra = @('--max_iterations', '1', 'agent.run_name=dummy')
    }
    'rres' {
        $Verb = 'train'; $Cb = 'wx_student.install_rres'; $N = '64'; $Seed = '1'
        Set-Default 'WX_STUDENT' "$Ck\g2.pt"
        Set-Default 'WX_RRES_SCALE' '0.5'
        # 配方同 train\rl\student\wx_rres.sh（老師的殘差 PPO 配方）
        $Extra = @("agent.run_name=rres_$Tag", 'agent.algorithm.gamma=0.998',
            "agent.algorithm.learning_rate=$(if ($env:LR) { $env:LR } else { '1e-4' })", 'agent.algorithm.desired_kl=0.005',
            "agent.actor.distribution_cfg.init_std=$(if ($env:INIT_STD) { $env:INIT_STD } else { '0.1' })",
            "agent.save_interval=$(if ($env:SAVE_EVERY) { $env:SAVE_EVERY } else { '25' })")
        if ($env:ENT) { $Extra += "agent.algorithm.entropy_coef=$env:ENT" }
        if ($env:WX_MAXIT) { $Extra += @('--max_iterations', $env:WX_MAXIT) }
        if ($env:RESUME) { $Extra += @('--checkpoint', $env:RESUME) }
    }
    'evalc' {
        Set-Default 'BITIDY_SCRIPT' $(if ($env:WX_EVALC_SCRIPT) { $env:WX_EVALC_SCRIPT } else { 'wx_student:StudentScript' })
        Set-Default 'WX_STUDENT' "$Ck\g2.pt"
        $N = '1024'; $Seed = '5'
    }
    'video' {
        Set-Default 'BITIDY_SCRIPT' 'wx_student:StudentScript'; Set-Default 'WX_STUDENT' "$Ck\g2.pt"
        Set-Default 'WX_VIDEO_DIR' "$Runs\vid_$Tag"; Set-Default 'BITIDY_RENDER_STEPS' '1800'
        Set-Default 'BITIDY_EYE' '0.16,-0.55,0.40'; Set-Default 'BITIDY_LOOK' '0.16,0,0.05'
        $Task = "$Task-Render"; $Cb = 'wx_student.install_video'; $N = '4'; $Seed = '9'
    }
    'inputs' {
        Set-Default 'BITIDY_SCRIPT' 'wx_student:StudentScript'; Set-Default 'WX_STUDENT' "$Ck\g2.pt"
        Set-Default 'WX_VIDEO_DIR' "$Runs\inp_$Tag"; Set-Default 'BITIDY_RENDER_STEPS' '1350'
        Set-Default 'BITIDY_EYE' '0.17,-0.95,0.80'; Set-Default 'BITIDY_LOOK' '0.17,0,0.02'
        $Task = "$Task-Render"; $Cb = 'wx_student.install_inputs'; $N = '4'; $Seed = '9'
    }
    { $_ -in 'dagger', 'evala', 'evalb', 'evale', 'segdata', 'wsegdata', 'fsac', 'vlarec', 'vlareplay' } {
        foreach ($v in 'BITIDY_BCRNN', 'BITIDY_RESIDUAL') {
            if (-not (Test-Path "env:$v") -or -not (Test-Path (Get-Item "env:$v").Value)) {
                throw "$Mode 需要老師檢查點 $v（預設 checkpoints\teacher\；找不到 $((Get-Item "env:$v" -EA SilentlyContinue).Value)）"
            }
        }
        switch ($Mode) {
            'dagger'   {
                # 原作者在大顯示記憶體 GPU 上跑 512 env、buffer 24 塊、batch 64 條序列。16 GB 的 4080 用那組會塞爆
                # （Windows 改用共享記憶體，一個 iteration 都跑不完），所以預設縮成 16 env、buffer 8、batch 8
                $Verb = 'play'; $Cb = 'wx_student.install_dagger'; $N = '16'; $Seed = '1'; Set-Default 'WX_OUT' "$Runs\$Tag.pt"
                Set-Default 'WX_BUF' '8'; Set-Default 'WX_B' '8'
            }
            'fsac'     { $Cb = 'wx_fsac.install_fsac'; $N = '512'; $Seed = '1'; Set-Default 'WX_OUT' "$Runs\${Tag}_fs.pt" }
            'evala'    { $env:BITIDY_SCRIPT = 'residual:ResidualScript'; Set-Default 'WX_CAMS' '0' }
            'evalb'    { $env:BITIDY_SCRIPT = 'wx_student:CoarseTeacher'; Set-Default 'WX_CAMS' '0' }
            'evale'    { $env:BITIDY_SCRIPT = 'wx_est:EstTeacher'; Set-Default 'WX_CAMS' '1' }
            'segdata'  { Set-Default 'BITIDY_SCRIPT' 'residual:ResidualScript'; $env:WX_SEG_COLLECT = '1'; Set-Default 'WX_SEG_DIR' "$Runs\segdata"; $Cb = 'wx_seg.install_segdata'; $N = '256'; $Seed = '3' }
            'wsegdata' { Set-Default 'BITIDY_SCRIPT' 'residual:ResidualScript'; $env:WX_WSEG_COLLECT = '1'; $env:WX_CAMS = '1'; Set-Default 'WX_SEG_DIR' "$Runs\wsegdata"; $Cb = 'wx_seg.install_wsegdata'; $N = '256'; $Seed = '3' }
            'vlarec'   { Set-Default 'BITIDY_SCRIPT' 'oracle_cup_basket_v2:CupBasketScriptV2'; $env:WX_CAMS = '1'; Set-Default 'WX_VLA_DIR' "$Runs\vla"; $Cb = 'vla_record.install_vla_record'; $N = '16'; $Seed = '21' }
            # MuJoCo 錄好的成功回合在 Isaac 只做渲染（sim\bimanual\mj_replay.py，user 11/22）：WX_REPLAY_DIR=<npz 目錄>
            'vlareplay' {
                $env:WX_CAMS = '1'; $Cb = 'mj_replay.install_mj_replay'; $N = '8'; $Seed = '21'
                Set-Default 'WX_VLA_DIR' "$Runs\vla_replay"; Set-Default 'BITIDY_CB_REPLAY' '1'; Set-Default 'BITIDY_CB_EPISODE_S' '600'
                Set-Default 'BITIDY_CB_SLIDE' '1'; Set-Default 'WX_SLIDE_DIR' (Join-Path $Repo 'cad\slide\usd'); Set-Default 'WX_DISTRACTORS' '0'
                foreach ($v in 'BITIDY_CB_BASE_BACK', 'BITIDY_CB_BASE_SIDE', 'BITIDY_CB_BASE_JITTER', 'BITIDY_CB_BASE_YAW') { Set-Default $v '0' }
            }
        }
    }
    'vlaeval' {
        # pi0.5 VLA 閉迴路評估（vla_eval.py）：場景設定同 gcp\vm_vla_collect.sh 的 vlarec 收資料（原廠夾爪）。
        # 策略伺服器另外在 WSL 跑（gcp\wsl_serve_pi05.sh，RTX 4080）；Isaac 預設用 4080 SUPER（CUDA 1）。
        # WX_VLAE_K=10|30（每塊 30 步執行前 K 步），每個 env 只算第一回合（同 SEED / WX_N 的場景每組設定都一樣）
        Set-Default 'BITIDY_CB_PALETTE' 'paint9'; Set-Default 'WX_TOP_POSE' 'D435'; Set-Default 'WX_REAL' '1'
        Set-Default 'BITIDY_CB_PHYS' 'gains,joints,mass,mat'; Set-Default 'BITIDY_CB_OBJ_SEP' '0.03'; Set-Default 'WX_ENV_SPACING' '6'
        if (-not (Test-Path env:WX_BG) -and (Test-Path (Join-Path $Repo 'assets_bg\wall'))) { $env:WX_BG = Join-Path $Repo 'assets_bg' }
        $env:WX_CAMS = '1'
        Set-Default 'WX_VLAE_OUT' (Join-Path $Runs 'vla_eval')
        if ($env:WX_GPU) { $env:CUDA_VISIBLE_DEVICES = $env:WX_GPU }
        elseif (-not ($KV | Where-Object { $_ -like 'CUDA_VISIBLE_DEVICES=*' })) { $env:CUDA_VISIBLE_DEVICES = '1' }
        $Cb = 'vla_eval.install_vla_eval'; $N = '64'; $Seed = '71'
    }
    'detrec' {
        # 偵測器合成資料（det_record.py）：每個循環隨機擺杯／碗／籃（各種姿態、套疊、放籃內），D435 頂部 1280x720 + 兩個腕部 640x480，
        # 存影像 + 實例遮罩 + JSON；之後用 sim\bimanual\det_labels.py（yolo_new 環境）轉成 YOLO-seg 標註
        Set-Default 'BITIDY_CB_PALETTE' 'paint9'; Set-Default 'WX_REAL' '1'; Set-Default 'WX_TOP_POSE' 'D435'
        Set-Default 'WX_R_PHYS' '0'; Set-Default 'WX_R_LAT' '0'
        $env:WX_CAMS = '1'; $env:WX_SEG_COLLECT = '1'; $env:WX_WSEG_COLLECT = '1'
        Set-Default 'WX_TOP_RES' '1280x720'; Set-Default 'WX_TOP_HFOV' '74.7'   # 渲染 fx = 0.92 x 910.6；det_record 再裁成 D435 彩色 fx = 910.6 x U(0.95,1.05)、主點 ±10 px
        Set-Default 'WX_WRIST_RENDER' '640x480'
        Set-Default 'WX_DESK_FAR_Y' '0.5'   # 桌子遠端（實景：桌子從畫面底部延伸到中上方）
        Set-Default 'WX_ENV_SPACING' '12'; Set-Default 'BITIDY_CB_EPISODE_S' '100000'
        if (-not (Test-Path env:WX_BG) -and (Test-Path (Join-Path $Repo 'assets_bg\wall'))) { $env:WX_BG = Join-Path $Repo 'assets_bg' }
        Set-Default 'WX_DET_DIR' (Join-Path $Repo 'datasets\sim_det_v1'); Set-Default 'WX_DET_TAG' $Tag
        # v1c（11/21）：兩臂都換成使用者的 Fin-Ray 夾爪（黑）+ 腕部相機座，OV9732 對角 90 度（WX_GRIPPER=stock 可換回原廠夾爪）
        Set-Default 'WX_GRIPPER' 'finray'; Set-Default 'WX_FINRAY_PAINT' '1'
        $Task = 'BiTidy-DetRec-SO101'; $Cb = 'det_record.install_det_record'; $N = '32'; $Seed = '41'
    }
    default { throw "unknown mode $Mode" }
}
# WX_GRIPPER=finray（Fin-Ray 夾爪 + 葉片 + 腕部相機座，sim\bimanual\finray.py）：USD 零件在 cad\finray\usd
if ($env:WX_GRIPPER -eq 'finray') { Set-Default 'WX_FINRAY_DIR' (Join-Path $Repo 'cad\finray\usd') }
# BITIDY_CB_SLIDE=1（T8 滑台 V10，user 11/22）：USD 在 cad\slide\usd（cad\slide\make_slide_usd.py 產生）
if ($env:BITIDY_CB_SLIDE -eq '1') { Set-Default 'WX_SLIDE_DIR' (Join-Path $Repo 'cad\slide\usd') }
if (-not $N)    { $N = '1024' }
if (-not $Seed) { $Seed = '5' }
if ($env:WX_N)  { $N = $env:WX_N }
if ($env:SEED)  { $Seed = $env:SEED }

Push-Location $Lab
try {
    # 學生要不要相機：看檢查點的 cfg.use_img
    if ($Mode -in 'evalc', 'rres' -and -not $env:WX_CAMS) {
        $env:WX_CAMS = (uv run --extra video python -c "import torch,sys;print(int(torch.load(sys.argv[1],map_location='cpu',weights_only=False)['cfg']['use_img']))" $env:WX_STUDENT).Trim()
    }
    $P = 'newton_mjwarp'
    if ($env:WX_CAMS -eq '1' -or $env:WX_TOP -eq '1' -or ($env:WX_REAL -eq '1' -and $env:WX_SYNTH -ne '1') -or $Mode -in 'video', 'inputs') {
        $P = 'newton_mjwarp,newton_renderer'
    }
    $UvArgs = @('run', '--extra', 'video', 'isaaclab', $Verb, '--rl_library', 'rsl_rl', '--task', $Task, '--num_envs', $N, '--seed', $Seed, '--visualizer', 'none')
    if ($Verb -eq 'play') {
        $CkPt = Get-ChildItem (Join-Path $Lab 'logs\rsl_rl\bitidy_cup_basket') -Recurse -Filter 'model_*.pt' -EA SilentlyContinue |
            Where-Object { $_.FullName -match 'dummy' } | Sort-Object LastWriteTime | Select-Object -Last 1
        if (-not $CkPt) { throw '找不到 dummy 檢查點，先跑：.\sim\wx_run.ps1 dummy init' }
        $UvArgs += @('--checkpoint', $CkPt.FullName)
    }
    if ($Cb) { $UvArgs += @('--external_callback', "isaaclab_tutorial.tasks.bimanual.$Cb") }
    $UvArgs += $Extra
    $UvArgs += "presets=$P"
    $Log = Join-Path $Runs "${Mode}_$Tag.log"
    "WX_RUN mode=$Mode tag=$Tag task=$Task n=$N seed=$Seed presets=$P cams=$env:WX_CAMS script=$env:BITIDY_SCRIPT student=$env:WX_STUDENT $(Get-Date -Format s)" | Set-Content $Log -Encoding utf8
    "uv $($UvArgs -join ' ')" | Add-Content $Log -Encoding utf8
    Write-Host "log: $Log"
    & uv @UvArgs 2>&1 | Tee-Object -FilePath $Log -Append
    $rc = $LASTEXITCODE
    "WX_EXIT=$rc $(Get-Date -Format s)" | Add-Content $Log -Encoding utf8
} finally {
    Pop-Location
}
exit $rc
