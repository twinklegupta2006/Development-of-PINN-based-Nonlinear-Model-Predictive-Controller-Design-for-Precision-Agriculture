
clear all

data = readtable("C:\Users\HP\Documents\Btech Project\Richards_PINN_dataset_final_timesteps_final.csv");

time       = data.time(:)';
depth      = data.depth(:)';
irrigation = data.irrigation(:)';
theta_true = data.theta(:)';

nodes         = 26;
N             = length(time);
num_timesteps = N / nodes;

%% ── Train / Val / Test split ─────────────────────────────

train_t = 3000;
val_t   = 500;
test_t  = num_timesteps - train_t - val_t;

train_idx = 1 : train_t * nodes;
val_idx   = (train_t*nodes + 1) : ((train_t+val_t)*nodes);
test_idx  = ((train_t+val_t)*nodes+1) : N;

%% ── LAG SETTINGS ─────────────────────────────────────────

nb = 5;   % irrigation lags
na = 10;   % theta lags

%% ── IRRIGATION LAGS ──────────────────────────────────────

irr_per_ts = irrigation(1:nodes:end);

irr_lag_ts = zeros(nb, num_timesteps);

for lag = 1:nb

    irr_lag_ts(lag,:) = ...
        [repmat(irr_per_ts(1),1,lag), ...
         irr_per_ts(1:num_timesteps-lag)];

end

irr_lag = repelem(irr_lag_ts,1,nodes);

%% ── THETA LAGS ───────────────────────────────────────────

theta_matrix = reshape(theta_true, nodes, num_timesteps);

theta_lag = zeros(na, N);

for lag = 1:na

    theta_lag_ts = ...
        [repmat(theta_matrix(:,1),1,lag), ...
         theta_matrix(:,1:num_timesteps-lag)];

    theta_lag(lag,:) = theta_lag_ts(:)';

end

%% ── NORMALIZATION ────────────────────────────────────────

T_max = max(time);
T_min = min(time);

Z_max = max(depth);
Z_min = min(depth);

I_max = max(irrigation);
I_min = min(irrigation);

theta_max = max(theta_true);
theta_min = min(theta_true);

t_n = (time - T_min)/(T_max - T_min);

z_n = (depth - Z_min)/(Z_max - Z_min);

irr_n = (irrigation - I_min)/(I_max - I_min);

irr_lag_n = (irr_lag - I_min)/(I_max - I_min);

theta_n = (theta_true - theta_min)/(theta_max - theta_min);

theta_lag_n = (theta_lag - theta_min)/(theta_max - theta_min);

%% ── BUILD FEATURE MATRIX ─────────────────────────────────

input_dim = 3 + nb + na;

build = @(idx) deal( ...
    [t_n(idx); ...
     z_n(idx); ...
     irr_n(idx); ...
     irr_lag_n(:,idx); ...
     theta_lag_n(:,idx)], ...
     theta_n(idx));

[Xtr, thtr] = build(train_idx);
[Xva, thva] = build(val_idx);
[Xte, thte] = build(test_idx);

Xtr = dlarray(Xtr,'CB');
Xva = dlarray(Xva,'CB');

theta_tr = dlarray(thtr,'CB');
theta_va = dlarray(thva,'CB');

%% ── NETWORK ──────────────────────────────────────────────

layers = [

    featureInputLayer(input_dim)

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(256)
    tanhLayer

    fullyConnectedLayer(1)

];

net = dlnetwork(layers);

%% ── TRAINING ─────────────────────────────────────────────

epochs = 2000;
lr     = 1e-4;

train_loss = [];
val_loss   = [];

trailingAvg   = [];
trailingAvgSq = [];

for epoch = 1:epochs

    [loss,grad] = dlfeval(@modelLoss,net,Xtr,theta_tr);

    [net,trailingAvg,trailingAvgSq] = adamupdate( ...
        net,grad, ...
        trailingAvg,trailingAvgSq, ...
        epoch,lr);

    train_loss(epoch) = extractdata(loss);

    val_loss(epoch) = extractdata( ...
        dlfeval(@modelLoss,net,Xva,theta_va));

    if mod(epoch,100)==0

        fprintf( ...
            "Epoch %d | Train %.4e | Val %.4e\n", ...
            epoch, ...
            train_loss(epoch), ...
            val_loss(epoch));

    end
end

%% ── PREDICTIONS ──────────────────────────────────────────

theta_pred_tr = extractdata(forward(net,dlarray(Xtr,'CB')));
theta_pred_va = extractdata(forward(net,dlarray(Xva,'CB')));
theta_pred_te = extractdata(forward(net,dlarray(double(Xte),'CB')));

% denormalize
theta_pred_tr = theta_pred_tr*(theta_max-theta_min) + theta_min;
theta_pred_va = theta_pred_va*(theta_max-theta_min) + theta_min;
theta_pred_te = theta_pred_te*(theta_max-theta_min) + theta_min;

thtr = thtr*(theta_max-theta_min) + theta_min;
thva = thva*(theta_max-theta_min) + theta_min;
thte = thte*(theta_max-theta_min) + theta_min;

%% ── SURFACE EXTRACTION ───────────────────────────────────

mask_tr = false(1,length(thtr));
mask_tr(1:nodes:end) = true;

mask_va = false(1,length(thva));
mask_va(1:nodes:end) = true;

mask_te = false(1,length(thte));
mask_te(1:nodes:end) = true;

theta_tr_s      = thtr(mask_tr);
theta_pred_tr_s = theta_pred_tr(mask_tr);

theta_va_s      = thva(mask_va);
theta_pred_va_s = theta_pred_va(mask_va);

theta_te_s      = thte(mask_te);
theta_pred_te_s = theta_pred_te(mask_te);

%% ── METRICS ──────────────────────────────────────────────

R2   = @(y,yhat) 1 - sum((y-yhat).^2) / sum((y-mean(y)).^2);

MAE  = @(y,yhat) mean(abs(y-yhat));

MSE  = @(y,yhat) mean((y-yhat).^2);

RMSE = @(y,yhat) sqrt(mean((y-yhat).^2));

% TRAIN
R2_train   = R2(theta_tr_s(:), theta_pred_tr_s(:));
MAE_train  = MAE(theta_tr_s(:), theta_pred_tr_s(:));
MSE_train  = MSE(theta_tr_s(:), theta_pred_tr_s(:));
RMSE_train = RMSE(theta_tr_s(:), theta_pred_tr_s(:));

% VALIDATION
R2_val   = R2(theta_va_s(:), theta_pred_va_s(:));
MAE_val  = MAE(theta_va_s(:), theta_pred_va_s(:));
MSE_val  = MSE(theta_va_s(:), theta_pred_va_s(:));
RMSE_val = RMSE(theta_va_s(:), theta_pred_va_s(:));

% TEST
R2_test   = R2(theta_te_s(:), theta_pred_te_s(:));
MAE_test  = MAE(theta_te_s(:), theta_pred_te_s(:));
MSE_test  = MSE(theta_te_s(:), theta_pred_te_s(:));
RMSE_test = RMSE(theta_te_s(:), theta_pred_te_s(:));

%% ── PRINT RESULTS ────────────────────────────────────────

fprintf("\n===== SURFACE THETA RESULTS =====\n")

fprintf("\n--- TRAIN ---\n")
fprintf("R2   : %.4f\n", R2_train)
fprintf("MAE  : %.4e\n", MAE_train)
fprintf("RMSE : %.4e\n", RMSE_train)
fprintf("MSE  : %.4e\n", MSE_train)

fprintf("\n--- VALIDATION ---\n")
fprintf("R2   : %.4f\n", R2_val)
fprintf("MAE  : %.4e\n", MAE_val)
fprintf("RMSE : %.4e\n", RMSE_val)
fprintf("MSE  : %.4e\n", MSE_val)

fprintf("\n--- TEST ---\n")
fprintf("R2   : %.4f\n", R2_test)
fprintf("MAE  : %.4e\n", MAE_test)
fprintf("RMSE : %.4e\n", RMSE_test)
fprintf("MSE  : %.4e\n", MSE_test)

%% ── TEST PLOT ────────────────────────────────────────────

time_te   = time(test_idx);
time_te_s = time_te(mask_te);

figure

plot(time_te_s,theta_te_s,'k','LineWidth',2)
hold on

plot(time_te_s,theta_pred_te_s,'r','LineWidth',1.5)

legend("Actual","Predicted")

title("TEST Surface Theta")

xlabel("Time")
ylabel("\theta")

grid on

%% ── LOSS PLOT ────────────────────────────────────────────

figure

plot(train_loss,'LineWidth',2)
hold on

plot(val_loss,'LineWidth',2)

legend("Train","Validation")

title("Loss")

grid on

%% ── CORRELATION ANALYSIS ─────────────────────────────────

surface_theta = theta_matrix(1,:);
surface_irr   = irr_per_ts;

theta_corr = zeros(1,na);

for lag = 1:na

    past_theta = ...
        [repmat(surface_theta(1),1,lag), ...
         surface_theta(1:end-lag)];

    C = corrcoef(surface_theta,past_theta);

    theta_corr(lag) = C(1,2);

end

irr_corr = zeros(1,nb);

for lag = 1:nb

    past_irr = ...
        [repmat(surface_irr(1),1,lag), ...
         surface_irr(1:end-lag)];

    C = corrcoef(surface_theta,past_irr);

    irr_corr(lag) = C(1,2);

end

%% ── THETA AUTOCORRELATION PLOT ───────────────────────────

figure

stem(1:na,theta_corr,'filled','LineWidth',2)

xlabel("Theta Lag")

ylabel("Correlation")

title("Correlation Between Past Theta and Current Theta")

grid on

%% ── IRRIGATION-THETA CORRELATION PLOT ────────────────────

figure

stem(1:nb,irr_corr,'filled','LineWidth',2)

xlabel("Irrigation Lag")

ylabel("Correlation")

title("Correlation Between Irrigation and Theta")

grid on

%% ── LOSS FUNCTION ────────────────────────────────────────

function [loss,grad] = modelLoss(net,X,theta_true)

    theta_pred = forward(net,X);

    loss = mean((theta_pred - theta_true).^2);

    grad = dlgradient(loss,net.Learnables);

end

% 
% ===== SURFACE THETA RESULTS =====
% 
% --- TRAIN ---
% R2   : 0.7269
% MAE  : 1.1046e-03
% RMSE : 2.6160e-03
% MSE  : 6.8433e-06
% 
% --- VALIDATION ---
% R2   : 0.8422
% MAE  : 1.1898e-03
% RMSE : 1.8769e-03
% MSE  : 3.5227e-06
% 
% --- TEST ---
% R2   : 0.8249
% MAE  : 1.3454e-03
% RMSE : 1.8352e
% MSE  : 3.3679e-06










% clc
% clear all 
% 
% data = readtable("C:\Users\HP\Documents\Btech Project\Richards_PINN_dataset_final_timesteps_final.csv");
% 
% time       = data.time(:)';
% depth      = data.depth(:)';
% irrigation = data.irrigation(:)';
% theta_true = data.theta(:)';
% h_true     = data.H(:)';
% 
% nodes         = 26;
% N             = length(time);
% num_timesteps = N / nodes;
% 
% %% ── Train / Val / Test split ─────────────────────────────
% 
% train_t = 3000;
% val_t   = 500;
% test_t  = num_timesteps - train_t - val_t;
% 
% train_idx = 1 : train_t * nodes;
% val_idx   = (train_t*nodes + 1)       : ((train_t+val_t)*nodes);
% test_idx  = ((train_t+val_t)*nodes+1) : N;
% 
% %% ── PAST IRRIGATION LAGS ─────────────────────────────────
% 
% nb = 10;
% 
% irr_per_ts = irrigation(1:nodes:end);
% 
% irr_lag_ts = zeros(nb, num_timesteps);
% 
% for lag = 1:nb
% 
%     irr_lag_ts(lag, :) = ...
%         [repmat(irr_per_ts(1), 1, lag), ...
%          irr_per_ts(1 : num_timesteps-lag)];
% 
% end
% 
% irr_lag = repelem(irr_lag_ts, 1, nodes);
% 
% %% ── NORMALISATION ────────────────────────────────────────
% 
% T_max = max(time);   
% T_min = min(time);
% 
% Z_max = max(depth);  
% Z_min = min(depth);
% 
% I_min = min(irrigation);   
% I_max = max(irrigation);
% 
% theta_min = min(theta_true);
% theta_max = max(theta_true);
% 
% t_n   = (time  - T_min) / (T_max - T_min);
% z_n   = (depth - Z_min) / (Z_max - Z_min);
% 
% irr_n = (irrigation - I_min) / (I_max - I_min);
% 
% irr_lag_n = (irr_lag - I_min) / (I_max - I_min);
% 
% theta_n = (theta_true - theta_min) / (theta_max - theta_min);
% 
% T_scale = T_max - T_min;
% T_shift = T_min;
% 
% Z_scale = Z_max - Z_min;
% Z_shift = Z_min;
% 
% I_scale = I_max - I_min;
% I_shift = I_min;
% 
% theta_scale = theta_max - theta_min;
% theta_shift = theta_min;
% 
% %% ── BUILD FEATURE MATRIX ─────────────────────────────────
% 
% input_dim = 3 + nb;
% 
% build = @(idx) deal( ...
%     [ t_n(idx) ; ...
%       z_n(idx) ; ...
%       irr_n(idx) ; ...
%       irr_lag_n(:, idx) ], ...
%       theta_true(idx));
% 
% [Xtr, thtr] = build(train_idx);
% [Xva, thva] = build(val_idx);
% [Xte, thte] = build(test_idx);
% 
% Xtr      = dlarray(Xtr,  'CB');
% theta_tr = dlarray(thtr, 'CB');
% 
% Xva      = dlarray(Xva,  'CB');
% theta_va = dlarray(thva, 'CB');
% 
% %% ── NETWORK ──────────────────────────────────────────────
% 
% layers = [
% 
%     featureInputLayer(input_dim)
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(256)
%     tanhLayer
% 
%     fullyConnectedLayer(1)
% 
% ];
% 
% net = dlnetwork(layers);
% 
% %% ── PARAMETERS ───────────────────────────────────────────
% 
% global theta_s theta_r alpha n Ks Kc ET0 zr
% 
% theta_s = 0.41;
% theta_r = 0.065;
% 
% alpha   = 7.5;
% n       = 1.89;
% 
% Ks      = 1.23e-5;
% 
% Kc      = 0.88;
% ET0     = 3.10e-8;
% 
% zr      = -0.13;
% 
% %% ── TRAINING ─────────────────────────────────────────────
% 
% epochs = 3000;
% lr     = 1e-4;
% 
% train_loss    = [];
% val_loss      = [];
% 
% trailingAvg   = [];
% trailingAvgSq = [];
% 
% for epoch = 1:epochs
% 
%     [loss, grad] = dlfeval(@modelLoss, ...
%         net, Xtr, theta_tr);
% 
%     [net, trailingAvg, trailingAvgSq] = adamupdate( ...
%         net, grad, ...
%         trailingAvg, trailingAvgSq, ...
%         epoch, lr);
% 
%     train_loss(epoch) = extractdata(loss);
% 
%     val_loss(epoch) = extractdata( ...
%         dlfeval(@modelLoss, net, Xva, theta_va));
% 
%     if mod(epoch,100)==0
% 
%         fprintf( ...
%             "Epoch %d | Train %.4e | Val %.4e\n", ...
%             epoch, ...
%             train_loss(epoch), ...
%             val_loss(epoch));
% 
%     end
% end
% 
% %% ── PREDICTIONS ──────────────────────────────────────────
% 
% % TRAIN
% theta_pred_tr = extractdata(forward(net, dlarray(Xtr,'CB')));
% 
% % VALIDATION
% theta_pred_va = extractdata(forward(net, dlarray(Xva,'CB')));
% 
% % TEST
% theta_pred_te = extractdata(forward(net, dlarray(double(Xte),'CB')));
% 
% %% ── SURFACE NODE EXTRACTION ──────────────────────────────
% 
% % TRAIN
% Ntr = length(thtr);
% 
% mask_tr = false(1,Ntr);
% mask_tr(1:nodes:end) = true;
% 
% theta_tr_s      = thtr(mask_tr);
% theta_pred_tr_s = theta_pred_tr(mask_tr);
% 
% % VALIDATION
% Nva = length(thva);
% 
% mask_va = false(1,Nva);
% mask_va(1:nodes:end) = true;
% 
% theta_va_s      = thva(mask_va);
% theta_pred_va_s = theta_pred_va(mask_va);
% 
% % TEST
% Nte = length(thte);
% 
% mask_te = false(1,Nte);
% mask_te(1:nodes:end) = true;
% 
% theta_te_s      = thte(mask_te);
% theta_pred_te_s = theta_pred_te(mask_te);
% 
% %% ── METRICS ──────────────────────────────────────────────
% 
% R2   = @(y,yhat) 1 - sum((y-yhat).^2) / sum((y-mean(y)).^2);
% 
% MAE  = @(y,yhat) mean(abs(y-yhat));
% 
% MSE  = @(y,yhat) mean((y-yhat).^2);
% 
% RMSE = @(y,yhat) sqrt(mean((y-yhat).^2));
% 
% % TRAIN
% R2_train   = R2(theta_tr_s(:), theta_pred_tr_s(:));
% MAE_train  = MAE(theta_tr_s(:), theta_pred_tr_s(:));
% MSE_train  = MSE(theta_tr_s(:), theta_pred_tr_s(:));
% RMSE_train = RMSE(theta_tr_s(:), theta_pred_tr_s(:));
% 
% % VALIDATION
% R2_val   = R2(theta_va_s(:), theta_pred_va_s(:));
% MAE_val  = MAE(theta_va_s(:), theta_pred_va_s(:));
% MSE_val  = MSE(theta_va_s(:), theta_pred_va_s(:));
% RMSE_val = RMSE(theta_va_s(:), theta_pred_va_s(:));
% 
% % TEST
% R2_test   = R2(theta_te_s(:), theta_pred_te_s(:));
% MAE_test  = MAE(theta_te_s(:), theta_pred_te_s(:));
% MSE_test  = MSE(theta_te_s(:), theta_pred_te_s(:));
% RMSE_test = RMSE(theta_te_s(:), theta_pred_te_s(:));
% 
% %% ── PRINT RESULTS ────────────────────────────────────────
% 
% fprintf("\n===== SURFACE THETA RESULTS =====\n")
% 
% fprintf("\n--- TRAIN ---\n")
% fprintf("R2   : %.4f\n", R2_train)
% fprintf("MAE  : %.4e\n", MAE_train)
% fprintf("RMSE : %.4e\n", RMSE_train)
% fprintf("MSE  : %.4e\n", MSE_train)
% 
% fprintf("\n--- VALIDATION ---\n")
% fprintf("R2   : %.4f\n", R2_val)
% fprintf("MAE  : %.4e\n", MAE_val)
% fprintf("RMSE : %.4e\n", RMSE_val)
% fprintf("MSE  : %.4e\n", MSE_val)
% 
% fprintf("\n--- TEST ---\n")
% fprintf("R2   : %.4f\n", R2_test)
% fprintf("MAE  : %.4e\n", MAE_test)
% fprintf("RMSE : %.4e\n", RMSE_test)
% fprintf("MSE  : %.4e\n", MSE_test)
% 
% %% ── PLOTS ────────────────────────────────────────────────
% 
% time_te   = time(test_idx);
% time_te_s = time_te(mask_te);
% 
% figure
% plot(time_te_s, theta_te_s, 'k', 'LineWidth',2)
% hold on
% plot(time_te_s, theta_pred_te_s, 'r', 'LineWidth',1.5)
% 
% legend("Actual","Predicted")
% 
% title("TEST Surface Theta")
% 
% xlabel("Time")
% ylabel("\theta")
% 
% grid on
% 
% figure
% 
% plot(train_loss,'LineWidth',2)
% hold on
% plot(val_loss,'LineWidth',2)
% 
% legend("Train","Validation")
% 
% title("Loss")
% 
% grid on
% 
% %% ── LOSS FUNCTION ────────────────────────────────────────
% 
% function [loss, grad] = modelLoss(net, X, theta_true)
% 
%     theta_pred = forward(net, X);
% 
%     loss = mean((theta_pred - theta_true).^2);
% 
%     grad = dlgradient(loss, net.Learnables);
% 
% end