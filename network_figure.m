function network_figure()
% ============================================================
% WS small-world demo (N=10, k=4 nearest-neighbor ring)
% Visualization: BAR + RED TREND LINE
% p = 0:0.1:1
% ============================================================

clc; close all;

% ------------------------
% Parameters
% ------------------------
N = 10;
k = 4;
p_list = 0:0.1:1.0;

nRuns = 200;     % average over realizations
rng(1);

C_mean = zeros(size(p_list));
L_mean = zeros(size(p_list));
T_mean = zeros(size(p_list));

% ------------------------
% Sweep p
% ------------------------
for ip = 1:numel(p_list)
    p = p_list(ip);

    C_runs = zeros(nRuns,1);
    L_runs = zeros(nRuns,1);
    T_runs = zeros(nRuns,1);

    for r = 1:nRuns
        A = ws_rewire_ring(N, k, p);
        C_runs(r) = avg_clustering_coeff(A);
        L_runs(r) = avg_shortest_path_length(A);
        T_runs(r) = triangle_count(A);
    end

    C_mean(ip) = mean(C_runs);
    L_mean(ip) = mean(L_runs);
    T_mean(ip) = mean(T_runs);
end

% ============================================================
% Figure 1: Clustering coefficient (BAR + RED LINE)
% ============================================================
figure('Name','Clustering coefficient','NumberTitle','off');
bar(p_list, C_mean, 0.7, 'FaceColor',[0.75 0.75 0.75]); hold on;
plot(p_list, C_mean, '-r', 'LineWidth', 2);
grid on;
xlabel('Rewiring probability p');
ylabel('Average clustering coefficient C');
title(sprintf('WS network (N=%d, k=%d): clustering vs p', N, k));

% ============================================================
% Figure 2: Average shortest path length (BAR + RED LINE)
% ============================================================
figure('Name','Shortest path length','NumberTitle','off');
bar(p_list, L_mean, 0.7, 'FaceColor',[0.75 0.75 0.75]); hold on;
plot(p_list, L_mean, '-r', 'LineWidth', 2);
grid on;
xlabel('Rewiring probability p');
ylabel('Average shortest path length L');
title(sprintf('WS network (N=%d, k=%d): path length vs p', N, k));

% ============================================================
% Figure 3: Number of triangles (BAR + RED LINE)
% ============================================================
figure('Name','Triangle count','NumberTitle','off');
bar(p_list, T_mean, 0.7, 'FaceColor',[0.75 0.75 0.75]); hold on;
plot(p_list, T_mean, '-r', 'LineWidth', 2);
grid on;
xlabel('Rewiring probability p');
ylabel('Number of triangles T');
title(sprintf('WS network (N=%d, k=%d): triangles vs p', N, k));

end

% ============================================================
% --- Helper functions (unchanged logic) ---
% ============================================================

function A = ws_rewire_ring(N, k, p)
A = false(N,N);
half = k/2;

% ring lattice
for i = 1:N
    for d = 1:half
        j = mod(i-1+d, N) + 1;
        A(i,j) = true;
        A(j,i) = true;
    end
end

% rewiring
for i = 1:N
    for d = 1:half
        j = mod(i-1+d, N) + 1;
        if rand < p
            A(i,j) = false; A(j,i) = false;
            neighbors = find(A(i,:));
            candidates = setdiff(1:N, [i, neighbors]);
            if ~isempty(candidates)
                newj = candidates(randi(numel(candidates)));
                A(i,newj) = true;
                A(newj,i) = true;
            else
                A(i,j) = true; A(j,i) = true;
            end
        end
    end
end
A(1:N+1:end) = false;
end

function C = avg_clustering_coeff(A)
A = double(A>0);
N = size(A,1);
Ci = zeros(N,1);
for i = 1:N
    nb = find(A(i,:));
    ki = numel(nb);
    if ki < 2, continue; end
    subA = A(nb,nb);
    Ei = nnz(triu(subA,1));
    Ci(i) = 2*Ei/(ki*(ki-1));
end
C = mean(Ci);
end

function L = avg_shortest_path_length(A)
G = graph(A>0);
D = distances(G);
mask = triu(true(size(D)),1) & isfinite(D);
L = mean(D(mask));
end

function T = triangle_count(A)
A = double(A>0);
A(1:size(A,1)+1:end) = 0;
T = trace(A^3)/6;
T = round(T);
end
