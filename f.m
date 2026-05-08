function fiedler_pop

%
%   POP hierarchy of the 0-1 problem
%
%   first test on sparsity
%

figure('Position', [100, 100, 1200, 600]);

%% --- Parameters (n is the only free parameter) ---


n              = 29 ; %NUMBER OF NODES

m_total        = n*(n-1)/2;
m_total_active = round(2.0 * n);    m_total_active = round(1.5 * n);
m_backbone     = round(1.01 * (n-1));
m_free         = m_total_active - m_backbone;
budget_frac    = 0.5;
B              = ceil(budget_frac * m_free);
n_random_trials = 1;           % number of random 0-1 trials

rng(6);%rng(0);

fprintf('n=%d  |  Fixed ON: %d  |  Free: %d  |  Budget B=%.1f  |  OFF: %d\n', ...
    n, m_backbone, m_free, B, m_total - m_total_active);

%% --- All possible edges ---
all_edges = [];
for i = 1:n-1
    for j = i+1:n
        all_edges = [all_edges; i j];
    end
end

%% --- Fixed backbone: spanning tree + random extras ---
perm       = randperm(n);
tree_edges = sort([perm(1:n-1)', perm(2:n)'], 2);
tree_idx   = zeros(n-1,1);
for k = 1:n-1
    tree_idx(k) = find(all_edges(:,1)==tree_edges(k,1) & ...
                       all_edges(:,2)==tree_edges(k,2));
end

non_tree_idx = setdiff((1:m_total)', tree_idx);
non_tree_idx = non_tree_idx(randperm(length(non_tree_idx)));
n_extra      = m_backbone - (n-1);
fixed_idx    = [tree_idx; non_tree_idx(1:n_extra)];
free_idx     = non_tree_idx(n_extra+1 : n_extra+m_free);

edges_on   = all_edges(fixed_idx, :);
edges_free = all_edges(free_idx,  :);

%% --- Build E_ij ---
make_Eij = @(i,j) sparse([i j i j],[i j j i],[1 1 -1 -1],n,n);
Eij_on   = cellfun(@(e) make_Eij(e(1),e(2)), num2cell(edges_on,  2), 'UniformOutput',false);
Eij_free = cellfun(@(e) make_Eij(e(1),e(2)), num2cell(edges_free,2), 'UniformOutput',false);
Eij_all  = [Eij_on; Eij_free];

%% --- Fixed Laplacian ---
L_fixed = zeros(n,n);
for k = 1:m_backbone
    L_fixed = L_fixed + full(Eij_on{k});
end
ev_fixed = sort(eig(L_fixed));
fprintf('lambda_2 of backbone alone:  %.4f\n', ev_fixed(2));

%% --- Random 0-1 baseline: single draw + trials for histogram ---
n_on = floor(B);                          % number of free edges to turn on

% Single random draw (this is the one we plot)
perm_f  = randperm(m_free);
x_init  = zeros(m_free, 1);
x_init(perm_f(1:n_on)) = 1;

L_init = L_fixed;
for k = 1:m_free
    if x_init(k) > 0
        L_init = L_init + full(Eij_free{k});
    end
end

ev_init   = sort(eig(L_init));
lam2_init = ev_init(2);
fprintf('\nlambda_2 random 0-1 draw:    %.4f\n', lam2_init);

%% --- Plot left panel: single random 0-1 allocation ---
xx_init = [ones(m_backbone,1); x_init];
subplot('Position', [0.04, 0.08, 0.44, 0.85]);
plot_fiedler(Eij_all, xx_init, m_backbone, ...
    sprintf('Random 0-1  (%d/%d free edges,  Budget = %d)', ...
    n_on, m_free, B));

%% --- SDP: maximize lambda_2 subject to budget using z in {-1,1} ---

for i=1:m_free
    z{i} = polyopt.modeling.Variable(i,'z{i}'); 
end
t   = polyopt.modeling.Variable(m_free+1,'t');

% Work on 1^\perp directly to avoid the unavoidable singularity along ones(n,1).
edges_active = [edges_on; edges_free];
m_active = size(edges_active,1);
Gtopo = graph(edges_active(:,1), edges_active(:,2), [], n);

T = minspantree(Gtopo, 'Method','s');   % simplest built-in way to get a spanning tree
R = incidence(T);         % sparse n x (n-1) signed incidence matrix
Q = R;
% Q = null(ones(1,n));

L_free_sdp = zeros(n,n);
for k = 1:m_free
    Ared = Eij_free{k};
    L_free_sdp = L_free_sdp + 0.5 * (z{k} + 1) * Ared;
end

L = L_fixed + L_free_sdp;

for i=1:m_free
    con(i) = [ z{i}^2 == 1  ];
end

susu = 0;
for i=1:m_free
    susu = susu + z{i};
end
con(1*m_free+1) = [ susu == 2*B - m_free     ];
con(1*m_free+2) = [ Q' * (L - t.*eye(n)) * Q >= 0 ];

epsi = 1.0e-3.*[1:m_free] + (1.0e-4.*[1:m_free]).^(2*i); epsi = zeros(m_free,1);
% rng(0);
% epsi = 10.*rand(m_free,1);
susu = 0;
for i=1:m_free
    susu = susu + 0.5 * epsi(i) * z{i};
end
obj = -t - susu;

%>>>
% con(1*m_free+3) = [t >= 3.288181998e-01];
% epsi = rand(m_free,1);
% susu = 0;
% for i=1:m_free
%     susu = susu + 0.5 * epsi(i) * z{i};
% end
% obj = -susu;
%<<<

model = polyopt.modeling.Model(obj, con);

% opts = struct('verbose', true, 'correlativeSparsity', true,...
%     'feasibilityTol', 1e-5, 'useChordalExtension', true,... 
%     'relRankTol', 1e-6, 'basis','supportCardinality',...
%     'supportCardinality', 1, 'forceExtraction', true);

 opts = struct('verbose', true, 'forceExtraction', false, 'relRankTol', 1e-2, ...
     'feasibilityTol', 1e-2, 'objSelectionTol', 1e-2, 'momentExtractTol', 1e-2, ...
     'useChordalExtension', true,'correlativeSparsity', false,...
     'chordalExtensionAlgorithm','MaximumCardinality',...
     'basis','supportCardinality','supportCardinality', 2);

 % opts = struct('verbose', true, 'forceExtraction', false, 'relRankTol', 1e-2, ...
 %     'feasibilityTol', 1e-2, 'objSelectionTol', 1e-2, 'momentExtractTol', 1e-2);

degree = 2;

result = model.solveMoment(degree, opts);

result.x{1}(1:end-1)
z_opt = round(result.x{1}(1:end-1));
x_opt = round((z_opt + 1)./2);
sum(x_opt)
B

% %% --- Verify SDP result with eigenvalue computation ---
L_opt = L_fixed;
for k = 1:m_free
    L_opt = L_opt + x_opt(k) * full(Eij_free{k});
end
ev_opt = sort(eig(L_opt));
t_opt = ev_opt(2);

fprintf('\nOptimal weights x:\n');
disp(x_opt);

%% --- Plot right panel: SDP optimized ---
xx_opt = [ones(m_backbone,1); x_opt];
subplot('Position', [0.50, 0.08, 0.44, 0.85]);
plot_fiedler(Eij_all, xx_opt, m_backbone, ...
    sprintf('SDP Relaxation  (+%.1f%% vs random draw)', ...
    100*(t_opt - lam2_init)/max(lam2_init,1e-10)));

% Tighten spacing between subplots
ax1.Position = [0.15  0.08  0.43  0.82];
ax2.Position = [0.42  0.08  0.43  0.82];

end

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
function plot_fiedler(Eij, x, n_fixed, titlestr)

n = size(Eij{1}, 1);
m = length(x);
x = max(x - 1e-6, zeros(m,1));

L = zeros(n,n);
for i = 1:m
    L = L + x(i).*Eij{i};
end

[fvec, fval] = eig(L);
fvec        = fvec(:,2);
fiedler_val = fval(2,2);

iii = find(fvec <  0);
jjj = find(fvec >= 0);

%% --- Node positions ---
anglesA = linspace(pi/2 + 0.15, 3*pi/2 - 0.15, max(length(iii),1));
anglesB = linspace(-pi/2 + 0.15, pi/2  - 0.15, max(length(jjj),1));
theta   = zeros(n,1);
theta(iii) = anglesA(1:length(iii));
theta(jjj) = anglesB(1:length(jjj));
px = cos(theta);
py = sin(theta);

ax = gca; cla(ax); hold(ax,'on'); axis(ax,'equal','off');

%% --- Background half-discs ---
fill(ax, [0; cos(linspace(pi/2, 3*pi/2, 150))'], ...
        [0; sin(linspace(pi/2, 3*pi/2, 150))'], ...
        [1.0 0.92 0.92], 'EdgeColor','none','FaceAlpha',0.45);
fill(ax, [0; cos(linspace(-pi/2, pi/2, 150))'], ...
        [0; sin(linspace(-pi/2, pi/2, 150))'], ...
        [0.90 0.93 1.0], 'EdgeColor','none','FaceAlpha',0.45);
plot(ax, [0 0], [-1.25 1.25], '--', 'Color',[0.6 0.6 0.6], 'LineWidth',1.2);

%% --- Unified weight normalisation across ALL edges ---
w_max = max(x);
if w_max < 1e-10, w_max = 1; end
lw_min = 0.5;
lw_max = 4.0;

col_fixed = [0.55 0.55 0.55];   % grey  — fixed backbone
col_free  = [0.95 0.45 0.05];   % orange — free/optimized

%% --- Draw edges: fixed first (underneath), free on top ---
for pass = 1:2
    for k = 1:m
        % if x(k) < 1e-10, continue; end
        is_fixed = (k <= n_fixed);
        if pass == 1 && ~is_fixed, continue; end
        if pass == 2 &&  is_fixed, continue; end

        [ei, ej] = find(tril(full(Eij{k}), -1));
        if isempty(ei), continue; end
        u = ei(1); v = ej(1);

        % Unified thickness proportional to weight
        lw    = lw_min + (lw_max - lw_min) * (x(k) / w_max);

        if is_fixed
            col   = col_fixed;
            alpha = 0.50;
            ls    = '-';
        else
            col   = col_free;
            alpha = 0.40 + 0.55*(x(k)/w_max);
            ls    = '-';
            if x(k) < 1e-10
                ls = '--';
                lw = 3;
                col = [0 0 1];
            end
        end

        p1   = [px(u); py(u)];
        p2   = [px(v); py(v)];
        mid  = (p1+p2)/2;
        perp = [-(p2(2)-p1(2)); p2(1)-p1(1)];
        perp = perp / (norm(perp)+1e-12);
        ctrl = mid + 0.15*perp;

        t_arc = linspace(0,1,60);
        bx = (1-t_arc).^2*p1(1) + 2*(1-t_arc).*t_arc*ctrl(1) + t_arc.^2*p2(1);
        by = (1-t_arc).^2*p1(2) + 2*(1-t_arc).*t_arc*ctrl(2) + t_arc.^2*p2(2);
        plot(ax, bx, by, ls, 'Color',[col alpha], 'LineWidth',lw);
    end
end

%% --- Draw nodes ---
node_r = 0.05;
for i = 1:n
    fc = [0.85 0.18 0.18];
    if ismember(i, jjj), fc = [0.15 0.35 0.85]; end
    t_c = linspace(0, 2*pi, 40);
    fill(ax, px(i)+node_r*cos(t_c), py(i)+node_r*sin(t_c), ...
         fc, 'EdgeColor','w', 'LineWidth',1.2);
    text(ax, px(i)*1.20, py(i)*1.20, num2str(i), ...
         'HorizontalAlignment','center','VerticalAlignment','middle', ...
         'FontSize',9,'FontWeight','bold','Color',[0.2 0.2 0.2]);
end

%% --- Partition labels ---
text(ax, -1.35, 0, 'Partition A', 'HorizontalAlignment','center', ...
    'FontSize',12,'FontWeight','bold','Color',[0.85 0.18 0.18],'Rotation',90);
text(ax,  1.35, 0, 'Partition B', 'HorizontalAlignment','center', ...
    'FontSize',12,'FontWeight','bold','Color',[0.15 0.35 0.85],'Rotation',-90);

%% --- Legend ---
h1 = plot(ax, NaN, NaN, '-', 'Color', col_fixed, 'LineWidth', 5);
h2 = plot(ax, NaN, NaN, '-', 'Color', col_free,  'LineWidth', 5);
legend([h1, h2], 'Fixed edges', 'Free edges', ...
       'Location', 'south', 'FontSize', 10, 'NumColumns', 2);

%% --- Fiedler value box ---
text(ax, 0, -1.65, sprintf('Fiedler value = %.4f', fiedler_val), ...
    'HorizontalAlignment','center', ...
    'FontSize',12,'FontWeight','bold','Color',[0.15 0.15 0.15], ...
    'BackgroundColor',[0.97 0.97 0.97],'EdgeColor',[0.8 0.8 0.8],'Margin',5);

%% --- Title ---
if nargin >= 4 && ~isempty(titlestr)
    title(ax, titlestr,'FontSize',13,'FontWeight','bold','Color',[0.2 0.2 0.2]);
end

xlim(ax,[-1.6 1.6]); ylim(ax,[-2.1 1.5]);
hold(ax,'off');
end
