function MF_bifurcation()
clc; close all;

%% ===== Parameters =====
beta = 1.0;

% Choose ONE representative b for "pair + triad" panel
%   beta < b < 4*beta  => clear hysteresis window
b_pt = 2.2 * beta;

% Axis ranges
a_min = 0;   a_max = 3.0 * beta;   na = 4000;
b_min = 0;   b_max = 6.0 * beta;   nb = 4000;

a = linspace(a_min, a_max, na);
b = linspace(b_min, b_max, nb);

%% ===== Figure layout =====
fig = figure('Color','w');
tl = tiledlayout(fig, 1, 3, 'Padding','compact', 'TileSpacing','compact');
title(tl, sprintf('Mean-field bifurcation diagrams (\\beta=%.2g)', beta), ...
    'Interpreter','tex', 'FontWeight','bold');

%% ========================================================================
% Panel 1: Pair-only (b=0), bifurcation vs a
%% ========================================================================
ax1 = nexttile; hold(ax1,'on'); grid(ax1,'on');
xlabel(ax1,'a'); ylabel(ax1,'m^*');
title(ax1,'Pair-only (b=0): m^*(a)');

% m=0 branch stability: stable for a<beta, unstable for a>beta
mask_stable0 = a < beta;
mask_unst0   = a > beta;

plot(ax1, a(mask_stable0), zeros(sum(mask_stable0),1), 'k-',  'LineWidth',2.2);
plot(ax1, a(mask_unst0),   zeros(sum(mask_unst0),1),   'k--', 'LineWidth',2.0);

% endemic branch for a>beta: m = 1 - beta/a (stable)
m_end = nan(size(a));
idx = a > beta;
m_end(idx) = 1 - beta ./ a(idx);
m_end = min(max(m_end,0),1);
plot(ax1, a, m_end, 'k-', 'LineWidth',2.2);

% mark TC
xline(ax1, beta, 'k:', 'LineWidth',1.6);
text(ax1, beta*1.02, 0.06, 'TC: a=\beta', 'FontSize',11, 'Color','k');

ylim(ax1,[0 1]);

legend(ax1, ...
    {'m=0 stable','m=0 unstable','endemic stable'}, ...
    'Location','southoutside');

%% ========================================================================
% Panel 2: Triad-only (a=0), bifurcation vs b  (THIS IS THE RIGHT AXIS)
%% ========================================================================
ax2 = nexttile; hold(ax2,'on'); grid(ax2,'on');
xlabel(ax2,'b'); ylabel(ax2,'m^*');
title(ax2,'Triad-only (a=0): m^*(b)');

% m=0 always stable
plot(ax2, b, zeros(size(b)), 'k-', 'LineWidth',2.2);

% Nonzero equilibria exist only if b >= 4*beta
m_plus  = nan(size(b));
m_minus = nan(size(b));
ok = b >= 4*beta;

m_plus(ok)  = (1 + sqrt(1 - 4*beta ./ b(ok))) / 2; % stable high
m_minus(ok) = (1 - sqrt(1 - 4*beta ./ b(ok))) / 2; % unstable threshold

plot(ax2, b, m_plus,  '-',  'LineWidth',2.2);   % stable (solid)
plot(ax2, b, m_minus, '--', 'LineWidth',2.0);   % unstable (dashed)

% mark SN at b=4beta
xline(ax2, 4*beta, 'k:', 'LineWidth',1.6);
text(ax2, 4*beta*1.02, 0.06, 'SN: b=4\beta', 'FontSize',11, 'Color','k');

% shade region where extra equilibria exist
yL = [0 0 1 1];
xL = [4*beta b_max b_max 4*beta];
p = patch(ax2, xL, yL, [0.8 0.8 0.8], 'EdgeColor','none', 'FaceAlpha',0.15);
uistack(p,'bottom');

ylim(ax2,[0 1]);
xlim(ax2,[b_min b_max]);

legend(ax2, {'m=0 stable','high stable','threshold unstable','bistable region'}, ...
    'Location','southoutside');

%% ========================================================================
% Panel 3: Pair + Triad (b fixed), bifurcation vs a
%% ========================================================================
ax3 = nexttile; hold(ax3,'on'); grid(ax3,'on');
xlabel(ax3,'a'); ylabel(ax3,'m^*');
title(ax3, sprintf('Pair + Triad: m^*(a) (b=%.2g)', b_pt));

% Plot m=0 branch (stable/unstable)
plot(ax3, a(a<beta), zeros(sum(a<beta),1), 'k-',  'LineWidth',2.2);
plot(ax3, a(a>beta), zeros(sum(a>beta),1), 'k--', 'LineWidth',2.0);

% Nonzero equilibria from quadratic:
% b m^2 + (a-b)m + (beta-a)=0
bval = b_pt;
Delta = (a + bval).^2 - 4*bval*beta;

mplus  = nan(size(a));
mminus = nan(size(a));
ok = Delta >= 0;
sqrtD = sqrt(Delta(ok));

mplus(ok)  = (-(a(ok)-bval) + sqrtD) ./ (2*bval);
mminus(ok) = (-(a(ok)-bval) - sqrtD) ./ (2*bval);

% keep only physical [0,1]
mplus(~(mplus>=0 & mplus<=1))   = nan;
mminus(~(mminus>=0 & mminus<=1))= nan;

% stability via f'(m*)
% f(m)= -βm + (1-m)(a m + b m^2)
% f'(m)= (a-β) + 2(b-a)m - 3 b m^2
fprime = @(m,aa) (aa-beta) + 2*(bval-aa).*m - 3*bval.*m.^2;

fp_plus  = fprime(mplus, a);
fp_minus = fprime(mminus, a);

stable_plus  = fp_plus  < 0;
stable_minus = fp_minus < 0;

% Plot branches with consistent styling (blue)
plot(ax3, a(stable_plus),  mplus(stable_plus),  '-',  'LineWidth',2.4);
plot(ax3, a(~stable_plus), mplus(~stable_plus), '--', 'LineWidth',2.0);

plot(ax3, a(stable_minus),  mminus(stable_minus),  '-',  'LineWidth',2.4);
plot(ax3, a(~stable_minus), mminus(~stable_minus), '--', 'LineWidth',2.0);

% Mark TC at a=beta
xline(ax3, beta, 'k:', 'LineWidth',1.6);
text(ax3, beta*1.02, 0.06, 'TC: a=\beta', 'FontSize',11, 'Color','k');

% If beta < b < 4beta, we have a positive a_SN and a hysteresis window (a_SN, beta)
if (bval > beta) && (bval < 4*beta)
    aSN = 2*sqrt(bval*beta) - bval;
    % double root at SN
    mSN = (bval - aSN) / (2*bval);

    % shade hysteresis window
    xH = [aSN beta beta aSN];
    yH = [0 0 1 1];
    ph = patch(ax3, xH, yH, [0.8 0.8 0.8], 'EdgeColor','none', 'FaceAlpha',0.18);
    uistack(ph,'bottom');

    % mark SN
    xline(ax3, aSN, 'k:', 'LineWidth',1.6);
    plot(ax3, aSN, mSN, 'ko', 'MarkerFaceColor','w', 'MarkerSize',7, 'LineWidth',1.2);

    % place label with offset to avoid overlap
    text(ax3, aSN*1.02, min(0.9, mSN+0.1), sprintf('SN: a_{SN}=%.3g', aSN), ...
        'FontSize',11, 'Color','k');
    text(ax3, (aSN+beta)/2, 0.92, 'bistable (hysteresis) window', ...
        'HorizontalAlignment','center', 'FontSize',10, 'Color',[0.2 0.2 0.2]);
end

ylim(ax3,[0 1]);
xlim(ax3,[a_min a_max]);

legend(ax3, ...
    {'m=0 stable','m=0 unstable','nonzero stable','nonzero unstable'}, ...
    'Location','southoutside');

end


