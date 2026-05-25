clc; clear; close all;

nodes = 1:10;

deg_regular = [4 4 4 4 4 4 4 4 4 4];
deg_ws      = [3 5 4 4 4 4 3 4 5 4];
deg_random  = [3 5 4 5 5 3 4 3 4 4];

%% -------- Figure 1: 最近邻耦合网络 --------
figure('Color','w');
bar(nodes, deg_regular);
xlabel('Node index');
ylabel('Degree');
title('Nearest-neighbor coupled network (p = 0)');
xticks(nodes);
ylim([0 6]);
grid on;

%% -------- Figure 2: Watts–Strogatz 网络 --------
figure('Color','w');
bar(nodes, deg_ws);
xlabel('Node index');
ylabel('Degree');
title('Watts–Strogatz network (0 < p < 1)');
xticks(nodes);
ylim([0 6]);
grid on;

%% -------- Figure 3: 随机网络 --------
figure('Color','w');
bar(nodes, deg_random);
xlabel('Node index');
ylabel('Degree');
title('Random network (p = 1)');
xticks(nodes);
ylim([0 6]);
grid on;
