function result = adaptive_threshold_visualization()
clc;

%% ---------------------- Global config ----------------------
beta = 1.0;
dt = 0.01;
saveEvery = 10;
dt_rec = dt * saveEvery;

downFactor = 5;                  % 下采样倍数
N = 60;
k = 8;
ensureConnected = false;

p_list = 0:0.01:1.00;

sigma_node = 0.015;
sigma_mean_factor = 0.000;
sigma_mean = sigma_mean_factor * sigma_node;

transition_method = "inflection";

%% ---------------------- clustering config ----------------------
prescanTarget = 800;         
prescanMaxAttempts = 15000;

stepW = 8;
smoothWin = 17;
marginRatio = 0.88;          % 边界舍弃阈值

%% ---------------------- models ----------------------
models = struct([]);

models(1).name = 'model1_pair_only';
models(1).scan = 'a';
models(1).b_fixed = 0.0;
models(1).r_const = 0.0;
models(1).a_start = 0.0;
models(1).a_end = 3.5*beta;

models(2).name = 'model2_triad_only';
models(2).scan = 'b';
models(2).a_fixed = 0.0;
models(2).r_const = 0.0;
models(2).b_start = 0.0;
models(2).b_end = 7.0*beta;

models(3).name = 'model3_pair_triad_r0';
models(3).scan = 'a';
models(3).b_fixed = 2.5*beta;
models(3).r_const = 0.0;
models(3).a_start = 0.0;
models(3).a_end = 3.5*beta;

models(4).name = 'model4_pair_triad_rpos';
models(4).scan = 'a';
models(4).b_fixed = 3.0*beta;
models(4).r_const = 0.015*beta;
models(4).a_start = 0.0;
models(4).a_end = 3.5*beta;

%% ---------------------- Mean-field bistable window ----------------------
aGrid = linspace(0, 4.0*beta, 8001).';
[aL3,aR3,hasBi3] = estimate_bistable_window_MF(beta, models(3).b_fixed, models(3).r_const, aGrid);
[aL4,aR4,hasBi4] = estimate_bistable_window_MF(beta, models(4).b_fixed, models(4).r_const, aGrid);

fprintf('MF: model3 hasBi=%d, [aL,aR]=[%.6f, %.6f]\n', hasBi3, aL3, aR3);
fprintf('MF: model4 hasBi=%d, [aL,aR]=[%.6f, %.6f]\n', hasBi4, aL4, aR4);

%% ---------------------- schedule ----------------------
Tb = 10;
Tf = 500;
Th = 100;

%% ---------------------- output root ----------------------
tag = ['sigma_' strrep(sprintf('%.3f', sigma_node), '.', 'p')];
outRoot = fullfile(pwd, ['adaptive_threshold_vis_', datestr(now,'yyyymmdd_HHMMSS')]);
if ~exist(outRoot,'dir'); mkdir(outRoot); end

fprintf('\nOutput directory:\n%s\n\n', outRoot);

%% ---------------------- sampling pool ----------------------
pool = [];
for mid = 1:numel(models)
    pool = [pool; mid, 0; mid, 1]; %#ok<AGROW>
end

%% ---------------------- Prescan ----------------------
pres = prescan_jump_slope_with_meta( ...
    prescanTarget, prescanMaxAttempts, pool, models, p_list, ensureConnected, ...
    N, k, beta, dt, saveEvery, dt_rec, downFactor, Tb, Tf, Th, transition_method, ...
    sigma_node, sigma_mean, stepW, smoothWin, ...
    hasBi3, aL3, aR3, hasBi4, aL4, aR4);

if numel(pres.jump) < 10
    error('Prescan 样本太少，无法稳定聚类。');
end

%% ---------------------- 2D clustering ----------------------
clu = build_cluster_labels_2d(pres);

fprintf('\nCluster centers (raw scale):\n');
disp(clu.centers_raw);
fprintf('Cluster counts:\n');
disp(clu.counts);

%% ---------------------- final boundary-based assignment ----------------------
n = numel(pres.jump);
label_final = -1 * ones(n,1,'int8');
keepFlag = false(n,1);
info(n,1) = struct('d1',[],'d2',[],'ratio',[],'cluster',[]); %#ok<AGROW>

for i = 1:n
    [lbl, keep, info_i] = assign_label_by_cluster_margin( ...
        pres.jump(i), pres.slope(i), clu, marginRatio);
    label_final(i) = lbl;
    keepFlag(i) = keep;
    info(i) = info_i;
end

fprintf('\nFinal counts after boundary discard:\n');
fprintf('  kept    = %d\n', sum(keepFlag));
fprintf('  discard = %d\n', sum(~keepFlag));
fprintf('  NONE(0)   = %d\n', sum(label_final==0));
fprintf('  FIRST(1)  = %d\n', sum(label_final==1));
fprintf('  SECOND(2) = %d\n', sum(label_final==2));

%% ---------------------- Visualization ----------------------
plot_all_figures(pres, clu, label_final, keepFlag, marginRatio, outRoot, tag);

%% ---------------------- save summary ----------------------
fid = fopen(fullfile(outRoot, [tag '_summary.txt']), 'w');
fprintf(fid, 'marginRatio = %.6f\n', marginRatio);
fprintf(fid, 'prescanTarget = %d\n', prescanTarget);
fprintf(fid, 'validSamples = %d\n', n);
fprintf(fid, 'kept = %d\n', sum(keepFlag));
fprintf(fid, 'discard = %d\n\n', sum(~keepFlag));

fprintf(fid, 'Cluster centers in raw scale:\n');
for i = 1:3
    fprintf(fid, 'cluster %d: jump=%.10f, slope=%.10f, count=%d, mappedLabel=%d\n', ...
        i, clu.centers_raw(i,1), clu.centers_raw(i,2), clu.counts(i), clu.labelOfCluster(i));
end

fprintf(fid, '\nFinal label counts:\n');
fprintf(fid, 'NONE(0)   = %d\n', sum(label_final==0));
fprintf(fid, 'FIRST(1)  = %d\n', sum(label_final==1));
fprintf(fid, 'SECOND(2) = %d\n', sum(label_final==2));
fprintf(fid, 'DISCARD   = %d\n', sum(label_final==-1));
fclose(fid);

%% ---------------------- output ----------------------
result = struct();
result.pres = pres;
result.clu = clu;
result.label_final = label_final;
result.keepFlag = keepFlag;
result.info = info;
result.outDir = outRoot;

fprintf('\nAll done. Figures are displayed and saved.\n');
end


%% =========================================================================
%%                          Prescan with metadata
%% =========================================================================
function pres = prescan_jump_slope_with_meta(prescanTarget, prescanMaxAttempts, pool, models, p_list, ensureConnected, ...
    N, k, beta, dt, saveEvery, dt_rec, downFactor, Tb, Tf, Th, transition_method, ...
    sigma_node, sigma_mean, stepW, smoothWin, hasBi3,aL3,aR3, hasBi4,aL4,aR4)

J = zeros(prescanTarget,1);
SL = zeros(prescanTarget,1);
MID = zeros(prescanTarget,1);
DIR = zeros(prescanTarget,1);
PVAL = zeros(prescanTarget,1);

cnt = 0;
tries = 0;

while cnt < prescanTarget
    tries = tries + 1;

    if tries > prescanMaxAttempts
        warning('Prescan only collected %d samples (max attempts reached)', cnt);
        break;
    end

    pick = randi(size(pool,1));
    mid = pool(pick,1);
    dirFlag = pool(pick,2);
    direction = ternary(dirFlag==0, 'forward', 'backward');

    p_rewire = p_list(randi(numel(p_list)));

    baseSeed = int32(999000 + 10*tries + 1000*mid + dirFlag);
    rng(double(baseSeed), 'twister');

    [A, tri, qbar] = generate_ws_with_triangles(N, k, p_rewire, ensureConnected);

    nRec_raw = floor((Tf + Th)/dt_rec) + 1;
    tRec_raw = (0:nRec_raw-1)' * dt_rec;

    x0 = ternary(strcmp(direction,'forward'), 0.01*ones(N,1), 0.90*ones(N,1));

    [~, lambda_raw, eta_raw, ~, burnParam] = make_record_param_and_burn( ...
        models(mid), direction, tRec_raw, Tf, Th, k, qbar, beta, full(eigs(A,1)), ...
        hasBi3,aL3,aR3, hasBi4,aL4,aR4);

    [X_true_raw, ~] = simulate_with_burnin_then_record_semanticA( ...
        A, tri, beta, models(mid).r_const, dt, saveEvery, ...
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
    MID(cnt) = mid;
    DIR(cnt) = dirFlag;
    PVAL(cnt) = p_rewire;
end

pres.jump = J(1:cnt);
pres.slope = SL(1:cnt);
pres.model_id = MID(1:cnt);
pres.dir_flag = DIR(1:cnt);   % 0=forward,1=backward
pres.p_rewire = PVAL(1:cnt);

fprintf('Prescan collected %d / %d samples\n', cnt, prescanTarget);
end


%% =========================================================================
%%                          2D Clustering label builder
%% =========================================================================
function clu = build_cluster_labels_2d(pres)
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
%%                          Plotting
%% =========================================================================
function plot_all_figures(pres, clu, label_final, keepFlag, marginRatio, outDir, tag)

jump = pres.jump(:);
slope = pres.slope(:);
n = numel(jump);

% ---------- figure 1: raw cluster ----------
f1 = figure('Name',[tag ' raw cluster'], 'Color','w', 'Position',[80 80 760 620], 'Visible','on');
gscatter(jump, slope, clu.idx, lines(3), 'o', 24);
hold on;
scatter(clu.centers_raw(:,1), clu.centers_raw(:,2), 220, 'k', 'p', 'filled');
text(clu.centers_raw(:,1), clu.centers_raw(:,2), compose('  C%d',1:3), ...
    'FontSize', 12, 'FontWeight', 'bold');
xlabel('jump', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('slopePeak', 'FontSize', 13, 'FontWeight', 'bold');
title(sprintf('%s - raw 2D clustering', tag), 'Interpreter','none', ...
    'FontSize', 14, 'FontWeight', 'bold');
box on; grid on;
drawnow;
safe_save_figure(f1, fullfile(outDir, [tag '_01_raw_cluster']));

% ---------- figure 2: mapped labels ----------
mappedLabelPerCluster = clu.labelOfCluster(clu.idx);
cLabel = zeros(n,3);
for i = 1:n
    cLabel(i,:) = label_to_rgb(mappedLabelPerCluster(i));
end

f2 = figure('Name',[tag ' mapped labels'], 'Color','w', 'Position',[110 110 760 620], 'Visible','on');
scatter(jump, slope, 28, cLabel, 'filled');
hold on;
scatter(clu.centers_raw(:,1), clu.centers_raw(:,2), 220, 'k', 'p', 'filled');
for k = 1:3
    txt = sprintf('C%d -> %s', k, label_name(clu.labelOfCluster(k)));
    text(clu.centers_raw(k,1), clu.centers_raw(k,2), ['  ' txt], ...
        'FontSize', 11, 'FontWeight', 'bold');
end
xlabel('jump', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('slopePeak', 'FontSize', 13, 'FontWeight', 'bold');
title(sprintf('%s - mapped labels', tag), 'Interpreter','none', ...
    'FontSize', 14, 'FontWeight', 'bold');
box on; grid on;
drawnow;
safe_save_figure(f2, fullfile(outDir, [tag '_02_mapped_labels']));

% ---------- figure 3: keep/discard ----------
f3 = figure('Name',[tag ' keep discard'], 'Color','w', 'Position',[140 140 760 620], 'Visible','on');
hold on;
maskKeep = keepFlag;
maskDiscard = ~keepFlag;
scatter(jump(maskKeep), slope(maskKeep), 28, [0.2 0.45 0.9], 'filled');
scatter(jump(maskDiscard), slope(maskDiscard), 36, [0.85 0.2 0.2], 'x', 'LineWidth', 1.2);
scatter(clu.centers_raw(:,1), clu.centers_raw(:,2), 220, 'k', 'p', 'filled');
xlabel('jump', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('slopePeak', 'FontSize', 13, 'FontWeight', 'bold');
title(sprintf('%s - keep/discard (marginRatio=%.2f)', tag, marginRatio), ...
    'Interpreter','none', 'FontSize', 14, 'FontWeight', 'bold');
legend({'kept','discarded','centers'}, 'Location','best');
box on; grid on;
drawnow;
safe_save_figure(f3, fullfile(outDir, [tag '_03_keep_discard']));

% ---------- figure 4: final labels ----------
f4 = figure('Name',[tag ' final labels'], 'Color','w', 'Position',[170 170 760 620], 'Visible','on');
hold on;

mask0 = (label_final == 0);
mask1 = (label_final == 1);
mask2 = (label_final == 2);
maskD = (label_final == -1);

if any(mask0), scatter(jump(mask0), slope(mask0), 30, label_to_rgb(0), 'filled'); end
if any(mask1), scatter(jump(mask1), slope(mask1), 30, label_to_rgb(1), 'filled'); end
if any(mask2), scatter(jump(mask2), slope(mask2), 30, label_to_rgb(2), 'filled'); end
if any(maskD), scatter(jump(maskD), slope(maskD), 34, [0 0 0], 'x', 'LineWidth',1.1); end

scatter(clu.centers_raw(:,1), clu.centers_raw(:,2), 220, 'k', 'p', 'filled');

xlabel('jump', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('slopePeak', 'FontSize', 13, 'FontWeight', 'bold');
title(sprintf('%s - final labels after boundary discard', tag), ...
    'Interpreter','none', 'FontSize', 14, 'FontWeight', 'bold');

legend_entries = {};
if any(mask0), legend_entries{end+1} = 'NONE(0)'; end
if any(mask1), legend_entries{end+1} = 'FIRST(1)'; end
if any(mask2), legend_entries{end+1} = 'SECOND(2)'; end
if any(maskD), legend_entries{end+1} = 'discard'; end
legend_entries{end+1} = 'centers';
legend(legend_entries, 'Location','best');

box on; grid on;
drawnow;
safe_save_figure(f4, fullfile(outDir, [tag '_04_final_labels']));

% ---------- figure 5: adaptive classification regions ----------
xMin = min(jump); xMax = max(jump);
yMin = min(slope); yMax = max(slope);
dx = max((xMax-xMin)*0.08, 1e-6);
dy = max((yMax-yMin)*0.08, 1e-6);

xg = linspace(xMin-dx, xMax+dx, 220);
yg = linspace(yMin-dy, yMax+dy, 220);
[XX, YY] = meshgrid(xg, yg);

Z = -1 * ones(size(XX)); % discard
for ii = 1:numel(XX)
    [lbl, keep] = assign_label_by_cluster_margin(XX(ii), YY(ii), clu, marginRatio);
    if keep
        Z(ii) = double(lbl);
    else
        Z(ii) = -1;
    end
end

RGB = zeros([size(Z), 3]);
for ii = 1:size(Z,1)
    for jj = 1:size(Z,2)
        RGB(ii,jj,:) = label_to_rgb(Z(ii,jj));
    end
end

f5 = figure('Name',[tag ' regions'], 'Color','w', 'Position',[200 200 820 660], 'Visible','on');
image(xg, yg, RGB);
set(gca, 'YDir', 'normal');
hold on;

if any(mask0), scatter(jump(mask0), slope(mask0), 18, 'w', 'filled', 'MarkerEdgeColor','k'); end
if any(mask1), scatter(jump(mask1), slope(mask1), 18, 'w', 'filled', 'MarkerEdgeColor','k'); end
if any(mask2), scatter(jump(mask2), slope(mask2), 18, 'w', 'filled', 'MarkerEdgeColor','k'); end
if any(maskD), scatter(jump(maskD), slope(maskD), 18, 'k', 'x', 'LineWidth',1.0); end

scatter(clu.centers_raw(:,1), clu.centers_raw(:,2), 220, 'k', 'p', 'filled');
xlabel('jump', 'FontSize', 13, 'FontWeight', 'bold');
ylabel('slopePeak', 'FontSize', 13, 'FontWeight', 'bold');
title(sprintf('%s - adaptive classification regions', tag), ...
    'Interpreter','none', 'FontSize', 14, 'FontWeight', 'bold');
box on; grid on;
drawnow;
safe_save_figure(f5, fullfile(outDir, [tag '_05_regions']));
end


function safe_save_figure(figHandle, basePath)
% 稳定保存：.fig + .png
    drawnow;
    pause(0.1);

    figFile = [basePath '.fig'];
    pngFile = [basePath '.png'];

    savefig(figHandle, figFile);
    exportgraphics(figHandle, pngFile, 'Resolution', 300);

    if exist(figFile, 'file') ~= 2
        warning('FIG 文件未成功保存: %s', figFile);
    end
    if exist(pngFile, 'file') ~= 2
        warning('PNG 文件未成功保存: %s', pngFile);
    end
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


function [param_t, lambdaRec, etaRec, paramName, burnParam] = make_record_param_and_burn(model, direction, tRec, Tf, Th, k, qbar, beta, rhoA, hasBi3,aL3,aR3, hasBi4,aL4,aR4) %#ok<INUSD>
nRec = numel(tRec);

if strcmp(model.scan,'a')
    paramName = 'a';
    a_start = model.a_start;
    a_end = model.a_end;

    if strcmp(direction,'forward')
        param_t = make_record_schedule_forward(tRec, Tf, Th, a_start, a_end);
        burn_a = a_start;
    else
        param_t = make_record_schedule_backward(tRec, Tf, Th, a_start, a_end);
        burn_a = a_end;
    end

    lambdaRec = param_t / k;
    etaRec = (model.b_fixed / qbar) * ones(nRec,1);

    burnParam.lambdaBurn = burn_a / k;
    burnParam.etaBurn = (model.b_fixed / qbar);

elseif strcmp(model.scan,'b')
    paramName = 'b';
    b_start = model.b_start;
    b_end = model.b_end;

    if strcmp(direction,'forward')
        param_t = linspace(b_start, b_end, nRec).';
        burn_b = b_start;
    else
        param_t = linspace(b_end, b_start, nRec).';
        burn_b = b_end;
    end

    lambdaRec = zeros(nRec,1);
    etaRec = param_t / qbar;

    burnParam.lambdaBurn = 0.0;
    burnParam.etaBurn = burn_b / qbar;
else
    error('Unknown scan mode.');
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
%%                          MF / topology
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


function rgb = label_to_rgb(lbl)
switch double(lbl)
    case -1
        rgb = [0.88 0.88 0.88];
    case 0
        rgb = [0.30 0.60 0.90];
    case 1
        rgb = [0.88 0.35 0.20];
    case 2
        rgb = [0.20 0.70 0.35];
    otherwise
        rgb = [0 0 0];
end
end


function s = label_name(lbl)
switch double(lbl)
    case 0
        s = 'NONE(0)';
    case 1
        s = 'FIRST(1)';
    case 2
        s = 'SECOND(2)';
    otherwise
        s = 'UNKNOWN';
end
end