function outRoot = GNN_LSTM_data_continuum()
% =========================================================================
% Continuum-of-mechanisms data generation for GNN-LSTM
%
% 标签定义：
%   0 = NONE
%   1 = FIRST
%   2 = SECOND
%
% 连续机制设置：
%   a = lambda * <k>  in [0, 3.5]
%   b = eta    * <s>  in [0, 7.0]
%   r                 in [0, 0.015]
%
% 生成思想：
%   每条轨迹随机抽取一个连续机制参数组合。
%   为了保留“参数扫描—相变形态—标签构造”的逻辑，每条轨迹随机选择一种扫描方式：
%       scan='a': a(t) 从 0 扫到 3.5，b 和 r 为该样本随机常数；
%       scan='b': b(t) 从 0 扫到 7.0，a 和 r 为该样本随机常数。
%   forward/backward 扫描均生成。
clc; close all;

%% ---------------------- Global config ----------------------
beta = 1.0;
dt = 0.01;
saveEvery = 10;
dt_rec = dt * saveEvery;

downFactor = 5;
dt_ds = dt_rec * downFactor;

N = 60;
k = 8;
ensureConnected = false;

p_list = 0:0.01:1.00;

sigma_node_list = [0.006];
sigma_mean_factor = 0.000;

win_gauss_raw = 250;
L_ref = 500;
offset_list = [0, 10, 15, 20];
nOffsets = numel(offset_list);

targetPerClass = 10000;
maxAttemptsTotal = 3000000;

transition_method = "inflection";

%% ---------------------- Continuum mechanism config ----------------------
contCfg = struct();
contCfg.a_min = 0.0;
contCfg.a_max = 3.5 * beta;
contCfg.b_min = 0.0;
contCfg.b_max = 7.0 * beta;
contCfg.r_min = 0.0;
contCfg.r_max = 0.015 * beta;

useHeldoutHighB = false;
b_hold_start = 5.5 * beta;

if useHeldoutHighB
    contCfg.b_min = b_hold_start;
    outTag = 'continuum_heldout_highB';
else
    outTag = 'continuum_full';
end

%% ---------------------- clustering config ----------------------
autoCluster = true;
prescanTarget = 800;
prescanMaxAttempts = 15000;

stepW = 8;
smoothWin = 17;

% 边界舍弃强度：
% ratio = d1/d2 越接近 1 越靠近边界
% ratio >= marginRatio -> discard
marginRatio = 0.88;

%% ---------------------- schedule ----------------------
Tb = 10;
Tf = 500;
Th = 100;

win_gauss = max(5, round(win_gauss_raw / downFactor));

fprintf('\n[Config] mode=%s | L_ref=%d | offsets=%s | targetPerClass=%d | marginRatio=%.3f\n', ...
    outTag, L_ref, mat2str(offset_list), targetPerClass, marginRatio);
fprintf('[Continuum ranges] a=[%.3f, %.3f], b=[%.3f, %.3f], r=[%.5f, %.5f], pScanA=%.2f\n', ...
    contCfg.a_min, contCfg.a_max, contCfg.b_min, contCfg.b_max, ...
    contCfg.r_min, contCfg.r_max, contCfg.pScanA);

%% ---------------------- output root ----------------------
outRoot = fullfile(pwd, ['outputs_continuum_L500_cluster2D_', outTag, '_', datestr(now,'yyyymmdd_HHMMSS')]);
if ~exist(outRoot,'dir'); mkdir(outRoot); end

%% ====================== per sigma ======================
for sidx = 1:numel(sigma_node_list)

    sigma_node = sigma_node_list(sidx);
    sigma_mean = sigma_mean_factor * sigma_node;

    subName = strrep(sprintf('sigma_%.3f', sigma_node), '.', 'p');
    outDir = fullfile(outRoot, subName);
    if ~exist(outDir,'dir'); mkdir(outDir); end

    h5name = fullfile(outDir, 'dataset.h5');
    if exist(h5name,'file'); delete(h5name); end

    %% ---------------------- Prescan ----------------------
    if autoCluster
        fprintf('\n[%s] Running continuum prescan...\n', subName);

        pres = prescan_jump_slope_with_meta_continuum( ...
            prescanTarget, prescanMaxAttempts, contCfg, p_list, ensureConnected, ...
            N, k, beta, dt, saveEvery, dt_rec, downFactor, Tb, Tf, Th, transition_method, ...
            sigma_node, sigma_mean, stepW, smoothWin);

        clu = build_cluster_labels_2d(pres);

        fprintf('[%s] cluster centers (raw scale):\n', subName);
        disp(clu.centers_raw);
        fprintf('[%s] cluster counts:\n', subName);
        disp(clu.counts);

        save_prescan_cluster_diagnostics(pres, clu, outDir, subName);
        save_prescan_source_breakdown_continuum(pres, clu, outDir, subName);
    else
        error('This version expects autoCluster=true.');
    end

    %% ---------------------- Allocate ----------------------
    S_total = 3 * targetPerClass;

    A_all    = zeros(N, N, S_total, 'single');
    Xraw_all = zeros(N, L_ref, nOffsets, S_total, 'single');
    Xtrd_all = zeros(N, L_ref, nOffsets, S_total, 'single');
    Xres_all = zeros(N, L_ref, nOffsets, S_total, 'single');
    y_all    = zeros(1, S_total, 'int8');

    % 保存连续机制元数据，便于复现实验和后续划分 held-out region
    a_ctrl_all   = zeros(1, S_total, 'single');   % 若 scan='a'，表示 a_end；若 scan='b'，表示 a_fixed
    b_ctrl_all   = zeros(1, S_total, 'single');   % 若 scan='b'，表示 b_end；若 scan='a'，表示 b_fixed
    r_ctrl_all   = zeros(1, S_total, 'single');
    scan_id_all  = zeros(1, S_total, 'int8');     % 1=a-scan, 2=b-scan
    dir_all      = zeros(1, S_total, 'int8');     % 0=forward, 1=backward
    p_all        = zeros(1, S_total, 'single');

    cnt = zeros(3,1);
    row = 0;
    triesTotal = 0;

    %% ---------------------- Main generation loop ----------------------
    while any(cnt < targetPerClass)

        triesTotal = triesTotal + 1;
        if triesTotal > maxAttemptsTotal
            error('Generation stuck at cnt=(%d,%d,%d)', cnt(1),cnt(2),cnt(3));
        end

        dirFlag = randi([0,1]);
        direction = ternary(dirFlag==0, 'forward', 'backward');

        p_rewire = p_list(randi(numel(p_list)));

        baseSeed = int32(100000*sidx + 10*triesTotal + dirFlag);
        rng(double(baseSeed), 'twister');

        [A, tri, qbar] = generate_ws_with_triangles(N, k, p_rewire, ensureConnected);

        nRec_raw = floor((Tf + Th)/dt_rec) + 1;
        tRec_raw = (0:nRec_raw-1)' * dt_rec;

        x0 = ternary(strcmp(direction,'forward'), 0.01*ones(N,1), 0.90*ones(N,1));

        mech = sample_continuum_mechanism(contCfg);

        [~, lambda_raw, eta_raw, ~, burnParam] = make_record_param_and_burn_continuum( ...
            mech, direction, tRec_raw, Tf, k, qbar);

        [X_true_raw, ~] = simulate_with_burnin_then_record_semanticA( ...
            A, tri, beta, mech.r_const, dt, saveEvery, ...
            burnParam.lambdaBurn, Tb, lambda_raw, burnParam.etaBurn, eta_raw, x0);

        rng(double(baseSeed + 9999), 'twister');
        X_obs_raw = clip01(double(X_true_raw) + sigma_node*randn(size(X_true_raw)));
        m_obs_raw = mean(X_obs_raw,2) + sigma_mean*randn(size(X_obs_raw,1),1);

        dsIdx = 1:downFactor:numel(tRec_raw);
        tRec = tRec_raw(dsIdx);
        X_obs = X_obs_raw(dsIdx,:);
        m_obs = m_obs_raw(dsIdx);

        T = numel(tRec);
        if T < 60
            continue;
        end

        %% ---------------------- Transition index ----------------------
        idxTrans = estimate_transition_index_generic(tRec, m_obs, transition_method);
        idxTrans = max(2, min(T-1, idxTrans));

        %% ---------------------- Metrics ----------------------
        jump = estimate_jump_around_index(m_obs, idxTrans, 5);
        m_s = smoothdata(m_obs, 'gaussian', smoothWin);
        slopePeak = estimate_slope_peak_from_smoothed(m_s, idxTrans, stepW);

        if ~isfinite(jump) || ~isfinite(slopePeak)
            continue;
        end

        %% ---------------------- 2D cluster labeling ----------------------
        [lbl, keepFlag, infoLab] = assign_label_by_cluster_margin(jump, slopePeak, clu, marginRatio); %#ok<NASGU>
        if ~keepFlag
            continue;
        end

        if (lbl==0 && cnt(1)>=targetPerClass) || ...
           (lbl==1 && cnt(2)>=targetPerClass) || ...
           (lbl==2 && cnt(3)>=targetPerClass)
            continue;
        end

        %% ---------------------- windows ----------------------
        okSample = true;

        Xraw_pack = zeros(N, L_ref, nOffsets, 'single');
        Xtrd_pack = zeros(N, L_ref, nOffsets, 'single');
        Xres_pack = zeros(N, L_ref, nOffsets, 'single');

        for io = 1:nOffsets
            backOffset = offset_list(io);

            idxEnd = idxTrans - backOffset;

            if idxEnd < 20
                okSample = false;
                break;
            end
            idxEnd = min(idxEnd, T);

            [X_resid_tmp, X_trend_tmp] = residual_gaussian_after_truncation(X_obs, win_gauss, idxEnd);

            Xraw_seg = double(X_obs(1:idxEnd,:));
            Xtrd_seg = double(X_trend_tmp(1:idxEnd,:));
            Xres_seg = double(X_resid_tmp(1:idxEnd,:));

            Xraw_in = take_last_L_with_pad(Xraw_seg, L_ref);
            Xtrd_in = take_last_L_with_pad(Xtrd_seg, L_ref);
            Xres_in = take_last_L_with_pad(Xres_seg, L_ref);

            Xraw_in = fill_nan_per_feature(Xraw_in);
            Xtrd_in = fill_nan_per_feature(Xtrd_in);
            Xres_in = fill_nan_per_feature(Xres_in);

            Xraw_pack(:,:,io) = single(Xraw_in.');
            Xtrd_pack(:,:,io) = single(Xtrd_in.');
            Xres_pack(:,:,io) = single(Xres_in.');
        end

        if ~okSample
            continue;
        end

        %% ---------------------- Save sample ----------------------
        A_store = build_A_for_storage_A0_only(A);

        row = row + 1;

        A_all(:,:,row) = single(A_store);
        Xraw_all(:,:,:,row) = Xraw_pack;
        Xtrd_all(:,:,:,row) = Xtrd_pack;
        Xres_all(:,:,:,row) = Xres_pack;
        y_all(1,row) = lbl;

        a_ctrl_all(1,row) = single(mech.a_ctrl);
        b_ctrl_all(1,row) = single(mech.b_ctrl);
        r_ctrl_all(1,row) = single(mech.r_const);
        scan_id_all(1,row) = int8(mech.scan_id);
        dir_all(1,row) = int8(dirFlag);
        p_all(1,row) = single(p_rewire);

        if lbl==0, cnt(1)=cnt(1)+1; end
        if lbl==1, cnt(2)=cnt(2)+1; end
        if lbl==2, cnt(3)=cnt(3)+1; end

        if mod(row,50)==0
            fprintf('[%s] accepted=%d | cnt(0,1,2)=(%d,%d,%d) | tries=%d | scan=%s | a=%.3f b=%.3f r=%.4f\n', ...
                subName, row, cnt(1), cnt(2), cnt(3), triesTotal, ...
                mech.scan, mech.a_ctrl, mech.b_ctrl, mech.r_const);
        end
    end

    fprintf('\n[%s] DONE total=%d | cnt(0/1/2)=(%d,%d,%d)\n', ...
        subName, row, cnt(1), cnt(2), cnt(3));

    %% ---------------------- Trim ----------------------
    A_all    = A_all(:,:,1:row);
    Xraw_all = Xraw_all(:,:,:,1:row);
    Xtrd_all = Xtrd_all(:,:,:,1:row);
    Xres_all = Xres_all(:,:,:,1:row);
    y_all    = y_all(:,1:row);

    a_ctrl_all  = a_ctrl_all(:,1:row);
    b_ctrl_all  = b_ctrl_all(:,1:row);
    r_ctrl_all  = r_ctrl_all(:,1:row);
    scan_id_all = scan_id_all(:,1:row);
    dir_all     = dir_all(:,1:row);
    p_all       = p_all(:,1:row);

    %% ---------------------- HDF5 Write ----------------------
    chunkS = min(16, row);

    h5create(h5name, '/A', size(A_all), ...
        'Datatype','single', 'ChunkSize',[N N chunkS]);
    h5write(h5name, '/A', A_all);

    h5create(h5name, '/X_raw', size(Xraw_all), ...
        'Datatype','single', 'ChunkSize',[N L_ref nOffsets chunkS]);
    h5write(h5name, '/X_raw', Xraw_all);

    h5create(h5name, '/X_trend', size(Xtrd_all), ...
        'Datatype','single', 'ChunkSize',[N L_ref nOffsets chunkS]);
    h5write(h5name, '/X_trend', Xtrd_all);

    h5create(h5name, '/X_resid', size(Xres_all), ...
        'Datatype','single', 'ChunkSize',[N L_ref nOffsets chunkS]);
    h5write(h5name, '/X_resid', Xres_all);

    h5create(h5name, '/y', size(y_all), 'Datatype','int8');
    h5write(h5name, '/y', y_all);

    h5create(h5name, '/offset_list', size(offset_list), 'Datatype','int32');
    h5write(h5name, '/offset_list', int32(offset_list));

    h5create(h5name, '/dt_ds', [1 1], 'Datatype','single');
    h5write(h5name, '/dt_ds', single(dt_ds));

    h5create(h5name, '/L_ref', [1 1], 'Datatype','int32');
    h5write(h5name, '/L_ref', int32(L_ref));

    h5create(h5name, '/N', [1 1], 'Datatype','int32');
    h5write(h5name, '/N', int32(N));

    h5create(h5name, '/a_ctrl', size(a_ctrl_all), 'Datatype','single');
    h5write(h5name, '/a_ctrl', a_ctrl_all);

    h5create(h5name, '/b_ctrl', size(b_ctrl_all), 'Datatype','single');
    h5write(h5name, '/b_ctrl', b_ctrl_all);

    h5create(h5name, '/r_ctrl', size(r_ctrl_all), 'Datatype','single');
    h5write(h5name, '/r_ctrl', r_ctrl_all);

    h5create(h5name, '/scan_id', size(scan_id_all), 'Datatype','int8');
    h5write(h5name, '/scan_id', scan_id_all);

    h5create(h5name, '/direction', size(dir_all), 'Datatype','int8');
    h5write(h5name, '/direction', dir_all);

    h5create(h5name, '/p_rewire', size(p_all), 'Datatype','single');
    h5write(h5name, '/p_rewire', p_all);

    fprintf('[%s] HDF5 saved successfully: %s\n', subName, h5name);

    %% ---------------------- meta.txt ----------------------
    fid = fopen(fullfile(outDir,'meta.txt'),'w');
    fprintf(fid,'mode=%s\n', outTag);
    fprintf(fid,'L_ref=%d\n', L_ref);
    fprintf(fid,'targetPerClass=%d\n', targetPerClass);
    fprintf(fid,'sigma_node=%.6f\n', sigma_node);
    fprintf(fid,'offset_list=%s\n', mat2str(offset_list));
    fprintf(fid,'marginRatio=%.4f\n', marginRatio);
    fprintf(fid,'a_range=[%.6f, %.6f]\n', 0.0, 3.5*beta);
    fprintf(fid,'b_range=[%.6f, %.6f]\n', contCfg.b_min, contCfg.b_max);
    fprintf(fid,'r_range=[%.6f, %.6f]\n', contCfg.r_min, contCfg.r_max);
    fprintf(fid,'pScanA=%.4f\n', contCfg.pScanA);
    fprintf(fid,'useHeldoutHighB=%d\n', useHeldoutHighB);
    fprintf(fid,'b_hold_start=%.6f\n', b_hold_start);
    fprintf(fid,'scan_id: 1=a-scan, 2=b-scan\n');
    fprintf(fid,'direction: 0=forward, 1=backward\n\n');

    fprintf(fid,'Cluster centers in raw scale:\n');
    for i = 1:3
        fprintf(fid,'cluster %d: jump=%.10f, slope=%.10f, count=%d, mappedLabel=%d\n', ...
            i, clu.centers_raw(i,1), clu.centers_raw(i,2), clu.counts(i), clu.labelOfCluster(i));
    end
    fprintf(fid,'Label map: 0=NONE, 1=FIRST, 2=SECOND\n');
    fclose(fid);

end

fprintf('\nAll finished! Root: %s\n', outRoot);

end

%% =========================================================================
%%                          Continuum prescan with metadata
%% =========================================================================
function pres = prescan_jump_slope_with_meta_continuum(prescanTarget, prescanMaxAttempts, contCfg, p_list, ensureConnected, ...
    N, k, beta, dt, saveEvery, dt_rec, downFactor, Tb, Tf, Th, transition_method, ...
    sigma_node, sigma_mean, stepW, smoothWin)

J = zeros(prescanTarget,1);
SL = zeros(prescanTarget,1);
SCAN = zeros(prescanTarget,1);
DIR = zeros(prescanTarget,1);
PVAL = zeros(prescanTarget,1);
ACTRL = zeros(prescanTarget,1);
BCTRL = zeros(prescanTarget,1);
RCTRL = zeros(prescanTarget,1);

cnt = 0;
tries = 0;

while cnt < prescanTarget
    tries = tries + 1;

    if tries > prescanMaxAttempts
        warning('Prescan only collected %d samples (max attempts reached)', cnt);
        break;
    end

    dirFlag = randi([0,1]);
    direction = ternary(dirFlag==0, 'forward', 'backward');

    p_rewire = p_list(randi(numel(p_list)));

    baseSeed = int32(999000 + 10*tries + dirFlag);
    rng(double(baseSeed), 'twister');

    [A, tri, qbar] = generate_ws_with_triangles(N, k, p_rewire, ensureConnected);

    nRec_raw = floor((Tf + Th)/dt_rec) + 1;
    tRec_raw = (0:nRec_raw-1)' * dt_rec;

    x0 = ternary(strcmp(direction,'forward'), 0.01*ones(N,1), 0.90*ones(N,1));

    mech = sample_continuum_mechanism(contCfg);

    [~, lambda_raw, eta_raw, ~, burnParam] = make_record_param_and_burn_continuum( ...
        mech, direction, tRec_raw, Tf, k, qbar);

    [X_true_raw, ~] = simulate_with_burnin_then_record_semanticA( ...
        A, tri, beta, mech.r_const, dt, saveEvery, ...
        burnParam.lambdaBurn, Tb, lambda_raw, burnParam.etaBurn, eta_raw, x0);

    rng(double(baseSeed + 7777), 'twister');
    X_obs_raw = clip01(double(X_true_raw) + sigma_node*randn(size(X_true_raw)));
    m_obs_raw = mean(X_obs_raw,2) + sigma_mean*randn(size(X_obs_raw,1),1);

    dsIdx = 1:downFactor:numel(tRec_raw);
    m_obs = m_obs_raw(dsIdx);

    T = numel(m_obs);
    if T < 50
        continue;
    end

    idxTrans = estimate_transition_index_generic((1:T)', m_obs, transition_method);
    idxTrans = max(2, min(T-1, idxTrans));

    jump = estimate_jump_around_index(m_obs, idxTrans, 5);

    m_s = smoothdata(m_obs, 'gaussian', smoothWin);
    slopePeak = estimate_slope_peak_from_smoothed(m_s, idxTrans, stepW);

    if ~isfinite(jump) || ~isfinite(slopePeak)
        continue;
    end

    cnt = cnt + 1;
    J(cnt) = jump;
    SL(cnt) = slopePeak;
    SCAN(cnt) = mech.scan_id;
    DIR(cnt) = dirFlag;
    PVAL(cnt) = p_rewire;
    ACTRL(cnt) = mech.a_ctrl;
    BCTRL(cnt) = mech.b_ctrl;
    RCTRL(cnt) = mech.r_const;
end

pres.jump = J(1:cnt);
pres.slope = SL(1:cnt);
pres.scan_id = SCAN(1:cnt);
pres.dir_flag = DIR(1:cnt);
pres.p_rewire = PVAL(1:cnt);
pres.a_ctrl = ACTRL(1:cnt);
pres.b_ctrl = BCTRL(1:cnt);
pres.r_ctrl = RCTRL(1:cnt);

fprintf('Continuum prescan collected %d / %d samples\n', cnt, prescanTarget);

end

%% =========================================================================
%%                          Continuum mechanism sampler
%% =========================================================================
function mech = sample_continuum_mechanism(contCfg)
% 生成一个连续机制。
% a_ctrl 与 b_ctrl 是控制参数层面的记录：
%   scan='a': a_ctrl=a_max, b_ctrl=b_fixed
%   scan='b': a_ctrl=a_fixed, b_ctrl=b_max

if rand < contCfg.pScanA
    mech.scan = 'a';
    mech.scan_id = int8(1);

    mech.a_start = contCfg.a_min;
    mech.a_end   = contCfg.a_max;

    mech.b_fixed = rand_range(contCfg.b_min, contCfg.b_max);
    mech.a_fixed = NaN;

    mech.a_ctrl = mech.a_end;
    mech.b_ctrl = mech.b_fixed;
else
    mech.scan = 'b';
    mech.scan_id = int8(2);

    mech.b_start = contCfg.b_min;
    mech.b_end   = contCfg.b_max;

    mech.a_fixed = rand_range(contCfg.a_min, contCfg.a_max);
    mech.b_fixed = NaN;

    mech.a_ctrl = mech.a_fixed;
    mech.b_ctrl = mech.b_end;
end

mech.r_const = rand_range(contCfg.r_min, contCfg.r_max);
end

function x = rand_range(lo, hi)
x = lo + (hi - lo) * rand;
end

function save_prescan_source_breakdown_continuum(pres, clu, outDir, tag)
fid = fopen(fullfile(outDir, sprintf('%s_source_breakdown_continuum.txt', tag)), 'w');
fprintf(fid, 'Breakdown by cluster / scan mode / direction\n');
fprintf(fid, 'scan_id: 1=a-scan, 2=b-scan\n');
fprintf(fid, 'dir_flag: 0=forward, 1=backward\n\n');

for c = 1:3
    maskC = (clu.idx == c);
    fprintf(fid, '=== Cluster %d | mappedLabel=%d | count=%d ===\n', ...
        c, clu.labelOfCluster(c), sum(maskC));
    for sid = 1:2
        for df = 0:1
            n = sum(maskC & pres.scan_id(:)==sid & pres.dir_flag(:)==df);
            fprintf(fid, 'scan_id=%d, dir=%d -> %d\n', sid, df, n);
        end
    end
    if any(maskC)
        fprintf(fid, 'a_ctrl: mean=%.4f, min=%.4f, max=%.4f\n', ...
            mean(pres.a_ctrl(maskC)), min(pres.a_ctrl(maskC)), max(pres.a_ctrl(maskC)));
        fprintf(fid, 'b_ctrl: mean=%.4f, min=%.4f, max=%.4f\n', ...
            mean(pres.b_ctrl(maskC)), min(pres.b_ctrl(maskC)), max(pres.b_ctrl(maskC)));
        fprintf(fid, 'r_ctrl: mean=%.5f, min=%.5f, max=%.5f\n', ...
            mean(pres.r_ctrl(maskC)), min(pres.r_ctrl(maskC)), max(pres.r_ctrl(maskC)));
    end
    fprintf(fid, '\n');
end

fclose(fid);
end


%% =========================================================================
%%                          2D Clustering label builder
%% =========================================================================
function clu = build_cluster_labels_2d(pres)
% 对 prescan 的 (jump, slope) 做二维三聚类
% cluster center 按总幅值排序：
%   最小 -> NONE(0)
%   中间 -> SECOND(2)
%   最大 -> FIRST(1)

    Xraw = [pres.jump(:), pres.slope(:)];
    Xfeat = log1p(Xraw);

    mu = mean(Xfeat, 1);
    sig = std(Xfeat, 0, 1);
    sig(sig < 1e-12) = 1;

    Z = (Xfeat - mu) ./ sig;

    rng(1, 'twister');
    [idx, C] = kmeans(Z, 3, ...
        'Replicates', 20, ...
        'MaxIter', 1000, ...
        'Display', 'final');

    Cfeat = C .* sig + mu;
    Craw = exp(Cfeat) - 1;

    score = sum(Craw, 2);
    [~, ord] = sort(score, 'ascend');

    labelOfCluster = zeros(3,1, 'int8');
    labelOfCluster(ord(1)) = int8(0); % NONE
    labelOfCluster(ord(2)) = int8(2); % SECOND
    labelOfCluster(ord(3)) = int8(1); % FIRST

    clu = struct();
    clu.Xraw = Xraw;
    clu.Xfeat = Xfeat;
    clu.mu = mu;
    clu.sig = sig;
    clu.idx = idx;
    clu.centers_z = C;
    clu.centers_feat = Cfeat;
    clu.centers_raw = Craw;
    clu.labelOfCluster = labelOfCluster;
    clu.counts = accumarray(idx, 1, [3,1]);
end

function [lbl, keepFlag, info] = assign_label_by_cluster_margin(jump, slopePeak, clu, marginRatio)
% 二维聚类标签 + 边界舍弃
%
% ratio = d1/d2
% 若 ratio >= marginRatio，则认为处于边界附近，舍弃

    xraw = [jump, slopePeak];
    xfeat = log1p(xraw);
    z = (xfeat - clu.mu) ./ clu.sig;

    C = clu.centers_z;
    d = sqrt(sum((C - z).^2, 2));

    [ds, ord] = sort(d, 'ascend');
    d1 = ds(1);
    d2 = ds(2);
    c1 = ord(1);

    info = struct();
    info.d1 = d1;
    info.d2 = d2;
    info.ratio = d1 / max(d2, 1e-12);
    info.cluster = c1;

    if info.ratio >= marginRatio
        lbl = int8(-1);
        keepFlag = false;
        return;
    end

    lbl = clu.labelOfCluster(c1);
    keepFlag = true;
end

%% =========================================================================
%%                          Visualization / diagnostics
%% =========================================================================
function save_prescan_cluster_diagnostics(pres, clu, outDir, tag)
    if ~exist(outDir, 'dir')
        mkdir(outDir);
    end

    X = [pres.jump(:), pres.slope(:)];
    idx = clu.idx;
    C = clu.centers_raw;

    f1 = figure('Visible','off');
    gscatter(X(:,1), X(:,2), idx);
    hold on;
    scatter(C(:,1), C(:,2), 180, 'k', 'p', 'filled');
    text(C(:,1), C(:,2), compose('  C%d', 1:3), ...
        'FontSize', 11, 'FontWeight', 'bold');
    xlabel('jump');
    ylabel('slopePeak');
    title(sprintf('%s - prescan clustering', tag), 'Interpreter', 'none');
    box on;
    savefig(f1, fullfile(outDir, sprintf('%s_prescan_cluster.fig', tag)));
    saveas(f1, fullfile(outDir, sprintf('%s_prescan_cluster.png', tag)));
    close(f1);

    f2 = figure('Visible','off');
    scatter(X(:,1), X(:,2), 12, 'filled', ...
        'MarkerFaceAlpha', 0.20, 'MarkerEdgeAlpha', 0.20);
    hold on;
    scatter(C(:,1), C(:,2), 200, 'r', 'p', 'filled');
    xlabel('jump');
    ylabel('slopePeak');
    title(sprintf('%s - prescan centers', tag), 'Interpreter', 'none');
    box on;
    savefig(f2, fullfile(outDir, sprintf('%s_prescan_centers.fig', tag)));
    saveas(f2, fullfile(outDir, sprintf('%s_prescan_centers.png', tag)));
    close(f2);

    fid = fopen(fullfile(outDir, sprintf('%s_cluster_info.txt', tag)), 'w');
    fprintf(fid, 'Cluster centers in raw scale:\n');
    for i = 1:3
        fprintf(fid, 'cluster %d: jump=%.10f, slope=%.10f, count=%d, mappedLabel=%d\n', ...
            i, C(i,1), C(i,2), clu.counts(i), clu.labelOfCluster(i));
    end
    fclose(fid);
end

function save_prescan_source_breakdown(pres, clu, outDir, tag)
    fid = fopen(fullfile(outDir, sprintf('%s_source_breakdown.txt', tag)), 'w');
    fprintf(fid, 'Breakdown by cluster / model / direction\n');
    fprintf(fid, 'dir_flag: 0=forward, 1=backward\n\n');

    for c = 1:3
        maskC = (clu.idx == c);
        fprintf(fid, '=== Cluster %d | mappedLabel=%d | count=%d ===\n', ...
            c, clu.labelOfCluster(c), sum(maskC));
        for mid = 1:4
            for df = 0:1
                n = sum(maskC & pres.model_id(:)==mid & pres.dir_flag(:)==df);
                fprintf(fid, 'model=%d, dir=%d -> %d\n', mid, df, n);
            end
        end
        fprintf(fid, '\n');
    end
    fclose(fid);
end

%% =========================================================================
%%                          Core helpers
%% =========================================================================
function jump = estimate_jump_around_index(m, idx, w)
m = double(m(:));
T = numel(m);
idx = max(2, min(T-1, idx));
w = max(2, w);

i1 = max(1, idx-w);
i2 = idx-1;
j1 = idx+1;
j2 = min(T, idx+w);

pre = median(m(i1:i2));
post = median(m(j1:j2));
jump = abs(post - pre);
end

function slopePeak = estimate_slope_peak_from_smoothed(m_s, idxTrans, stepW)
m_s = double(m_s(:));
T = numel(m_s);

idxTrans = max(2, min(T-1, idxTrans));
iL = max(2, idxTrans - stepW);
iR = min(T, idxTrans + stepW);

dm = diff(m_s(iL:iR));
slopePeak = max(abs(dm));

if isempty(slopePeak) || isnan(slopePeak)
    slopePeak = 0;
end
end

function idxTrans = estimate_transition_index_generic(t, m_obs, method) %#ok<INUSD>
n = numel(t);
m = double(m_obs(:));

m_s = smoothdata(m, 'gaussian', 31);
dm = gradient(m_s);

i0 = max(1, round(0.05*n));
i1 = min(n, round(0.95*n));

[~, imax] = max(abs(dm(i0:i1)));
idxTrans = i0 + imax - 1;
end

function [R, Trend] = residual_gaussian_after_truncation(Y, win, idxCut)
if isvector(Y)
    Y = Y(:);
end

Y = double(Y);
[T,D] = size(Y);
idxCut = max(1, min(T, idxCut));

Ytr = Y(1:idxCut,:);
trend = smoothdata(Ytr, 1, 'gaussian', win);
resid = Ytr - trend;

R = NaN(T,D);
Trend = NaN(T,D);

R(1:idxCut,:) = resid;
Trend(1:idxCut,:) = trend;
end

function Y = take_last_L_with_pad(X, L)
T = size(X,1);

if isempty(X)
    error('take_last_L_with_pad: input X is empty.');
end

if T >= L
    Y = X(T-L+1:T, :);
else
    pad = repmat(X(1,:), L-T, 1);
    Y = [pad; X];
end
end

function Y = fill_nan_per_feature(Y)
Y = double(Y);
for j = 1:size(Y,2)
    col = Y(:,j);
    bad = isnan(col);

    if any(~bad)
        med = median(col(~bad));
    else
        med = 0;
    end

    col(bad) = med;
    Y(:,j) = col;
end
end

%% =========================================================================
%%                          Network / dynamics
%% =========================================================================
function [A, tri, qbar] = generate_ws_with_triangles(N, k, p, ensureConnected)
maxTries = 200;
for tr = 1:maxTries
    A = smallworld_ws_adj(N, k, p, ensureConnected);
    A = sparse(A);
    A(1:N+1:end)=0;

    if nnz(A - A.') ~= 0
        continue;
    end

    tri = closed_triangle_triads(A);
    M3 = size(tri,1);
    qbar = 3*M3/N;

    if qbar > 0
        return;
    end
end
error('No triangles found.');
end


function [param_t, lambdaRec, etaRec, paramName, burnParam] = make_record_param_and_burn_continuum(mech, direction, tRec, Tf, k, qbar)
nRec = numel(tRec);

if qbar <= 0
    error('qbar must be positive because eta=b/<s> is used.');
end

if strcmp(mech.scan, 'a')
    paramName = 'a';

    if strcmp(direction, 'forward')
        param_t = make_record_schedule_forward(tRec, Tf, 0, mech.a_start, mech.a_end);
        burn_a = mech.a_start;
    else
        param_t = make_record_schedule_backward(tRec, Tf, 0, mech.a_start, mech.a_end);
        burn_a = mech.a_end;
    end

    lambdaRec = param_t / k;
    etaRec = (mech.b_fixed / qbar) * ones(nRec,1);

    burnParam.lambdaBurn = burn_a / k;
    burnParam.etaBurn = mech.b_fixed / qbar;

elseif strcmp(mech.scan, 'b')
    paramName = 'b';

    if strcmp(direction, 'forward')
        param_t = make_record_schedule_forward(tRec, Tf, 0, mech.b_start, mech.b_end);
        burn_b = mech.b_start;
    else
        param_t = make_record_schedule_backward(tRec, Tf, 0, mech.b_start, mech.b_end);
        burn_b = mech.b_end;
    end

    lambdaRec = (mech.a_fixed / k) * ones(nRec,1);
    etaRec = param_t / qbar;

    burnParam.lambdaBurn = mech.a_fixed / k;
    burnParam.etaBurn = burn_b / qbar;

else
    error('Unknown continuum scan mode.');
end
end



function a_t = make_record_schedule_forward(tRec, Tf, Th, a_start, a_end) %#ok<INUSD>
a_t = zeros(size(tRec));
for it = 1:numel(tRec)
    tk = tRec(it);
    if tk <= Tf
        a_t(it) = a_start + (a_end - a_start)*(tk / Tf);
    else
        a_t(it) = a_end;
    end
end
end

function a_t = make_record_schedule_backward(tRec, Tf, Th, a_start, a_end) %#ok<INUSD>
a_t = zeros(size(tRec));
for it = 1:numel(tRec)
    tk = tRec(it);
    if tk <= Tf
        a_t(it) = a_end + (a_start - a_end)*(tk / Tf);
    else
        a_t(it) = a_start;
    end
end
end


function [Xrec, mrec] = simulate_with_burnin_then_record_semanticA(A, tri, beta, r_const, dt, saveEvery, lambdaBurn, Tb, lambdaRec, etaBurn, etaRec, x0)

N = size(A,1);
nBurn = round(Tb/dt);
nRec = numel(lambdaRec);

tri = int32(tri);
ai = double(tri(:,1));
bi = double(tri(:,2));
ci = double(tri(:,3));

x = clip01(x0);

for it = 1:nBurn
    Ax = A*x;
    H = triadic_pressure(x, ai, bi, ci, N);
    dx = r_const - beta*x + (1-x).*(lambdaBurn*Ax + etaBurn*H);
    x = clip01(x + dt*dx);
end

Xrec = zeros(nRec, N, 'single');
mrec = zeros(nRec, 1);

for kRec = 1:nRec
    Xrec(kRec,:) = single(x);
    mrec(kRec) = mean(x);

    if kRec == nRec
        break;
    end

    lam = lambdaRec(kRec);
    eta = etaRec(kRec);

    for s = 1:saveEvery
        Ax = A*x;
        H = triadic_pressure(x, ai, bi, ci, N);
        dx = r_const - beta*x + (1-x).*(lam*Ax + eta*H);
        x = clip01(x + dt*dx);
    end
end
end

function H = triadic_pressure(x, a, b, c, N)
xa = x(a);
xb = x(b);
xc = x(c);

Ha = xb .* xc;
Hb = xa .* xc;
Hc = xa .* xb;

idx = [a; b; c];
val = [Ha; Hb; Hc];
H = accumarray(idx, val, [N,1], @sum, 0);
end

%% =========================================================================
%%                          MF / topology / storage
%% =========================================================================
function [aL, aR, hasBistable] = estimate_bistable_window_MF(beta, bval, rval, aGrid)
nphys = zeros(size(aGrid));
for i = 1:numel(aGrid)
    a = aGrid(i);
    rr = roots([bval, (a-bval), (beta-a), -rval]);
    rr = rr(abs(imag(rr)) < 1e-10);
    rr = real(rr);
    rr = rr(rr >= -1e-10 & rr <= 1+1e-10);
    nphys(i) = numel(rr);
end

mask3 = (nphys >= 3);
idx = find(mask3);

if isempty(idx)
    aL = NaN;
    aR = NaN;
    hasBistable = false;
else
    aL = aGrid(idx(1));
    aR = aGrid(idx(end));
    hasBistable = true;
end
end

function A_store = build_A_for_storage_A0_only(A)
A0 = spones(A);
A0 = A0 - spdiags(diag(A0),0,size(A0,1),size(A0,2));
A_store = full(double(A0));
end

function tri = closed_triangle_triads(A)
A = sparse(A>0);
N = size(A,1);

tri_list = zeros(0,3);

for i = 1:N
    nb = find(A(i,:));
    if numel(nb) < 2
        continue;
    end
    for p = 1:numel(nb)-1
        j = nb(p);
        for q = p+1:numel(nb)
            k = nb(q);
            if A(j,k) ~= 0
                tri_list(end+1,:) = sort([i j k]); %#ok<AGROW>
            end
        end
    end
end

tri_list = unique(tri_list,'rows');
tri = int32(tri_list);
end

function A = smallworld_ws_adj(N, k, p, ensureConnected)
if mod(k,2) ~= 0
    error('k must be even.');
end
if p < 0 || p > 1
    error('p must be in [0,1].');
end

maxTries = 200;
for trial = 1:maxTries
    A = sparse(N,N);
    half = k/2;

    for i = 1:N
        for d = 1:half
            j = mod(i-1+d, N) + 1;
            A(i,j) = 1;
            A(j,i) = 1;
        end
    end

    for i = 1:N
        for d = 1:half
            j = mod(i-1+d, N) + 1;
            if rand < p
                A(i,j) = 0;
                A(j,i) = 0;

                neighbors = find(A(i,:));
                candidates = setdiff(1:N, [i, neighbors]);

                if isempty(candidates)
                    A(i,j) = 1;
                    A(j,i) = 1;
                else
                    newj = candidates(randi(numel(candidates)));
                    A(i,newj) = 1;
                    A(newj,i) = 1;
                end
            end
        end
    end

    A(1:N+1:end) = 0;

    if ~ensureConnected
        break;
    else
        G = graph(A>0);
        cc = conncomp(G);
        if numel(unique(cc)) == 1
            break;
        end
    end
end

A = double(A);
end

%% =========================================================================
%%                          Basic utils
%% =========================================================================
function y = clip01(x)
y = min(1,max(0,x));
end

function out = ternary(cond, a, b)
if cond
    out = a;
else
    out = b;
end
end