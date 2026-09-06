clc
clear all 
data = readtable("C:\Users\HP\Documents\Btech Project\Richards_PINN_dataset_final.csv");

time = data.time(:)';
depth = data.depth(:)';
irrigation = data.irrigation(:)';
theta_true = data.theta(:)';
h_true = data.H(:)';

nodes = 26;
N = length(time);
num_timesteps = N / nodes;

train_t = 3000;
val_t   = 500;
test_t  = num_timesteps - train_t - val_t;

train_idx = 1 : train_t * nodes;
val_idx   = (train_t*nodes + 1) : ((train_t+val_t)*nodes);
test_idx  = ((train_t+val_t)*nodes + 1) : N;

%% NORMALIZATION
T_max = max(time);
Z_max = max(depth);

I_min = min(irrigation);
I_max = max(irrigation);

t_n = time / T_max;
z_n = depth / Z_max;
irr_n = (irrigation - I_min)/(I_max - I_min);

I_scale = I_max - I_min;
I_shift = I_min;

%% BUILD
build = @(idx) deal( ...
    [ t_n(idx) ; z_n(idx) ; irr_n(idx) ], ...
    theta_true(idx), ...
    h_true(idx) );

[Xtr,thtr,htr] = build(train_idx);
[Xva,thva,hva] = build(val_idx);
[Xte,thte,hte] = build(test_idx);

Xtr = dlarray(Xtr,'CB');
theta_tr = dlarray(thtr,'CB');
h_tr = dlarray(htr,'CB');

Xva = dlarray(Xva,'CB');
theta_va = dlarray(thva,'CB');
h_va = dlarray(hva,'CB');

%% NETWORK
layers = [
featureInputLayer(3)

fullyConnectedLayer(128)
tanhLayer

fullyConnectedLayer(128)
tanhLayer

fullyConnectedLayer(128)
tanhLayer

fullyConnectedLayer(128)
tanhLayer

fullyConnectedLayer(128)
tanhLayer

fullyConnectedLayer(1)
% % functionLayer(@(x) exp(x), 'Name','exp_output')
functionLayer(@(x) log(1+exp(x)), 'Name','softplus')
];
net = dlnetwork(layers);

%% PARAMETERS
global theta_s theta_r alpha n Ks Kc ET0 zr 

theta_s=0.41;
theta_r=0.538;
alpha=7.5;
n=2;

Ks=1.23e-5;
Kc=0.88;
ET0=3.10e-8;
zr=-0.13;

%% TRAINING
epochs=4000;
lr=1e-4;

train_loss=[];
val_loss=[];

trailingAvg=[];
trailingAvgSq=[];

for epoch=1:epochs

   [loss,grad]=dlfeval(@modelLoss,net,Xtr,theta_tr,h_tr,I_scale,I_shift,T_max,Z_max);

    % grad = dlupdate(@(g) max(min(g,1),-1),grad);

    [net,trailingAvg,trailingAvgSq]=adamupdate(net,grad,...
        trailingAvg,trailingAvgSq,epoch,lr);

    train_loss(epoch)=extractdata(loss);

    val_loss(epoch)=extractdata(dlfeval(@modelLoss,net,Xva,theta_va,h_va,I_scale,I_shift,T_max,Z_max));

    if mod(epoch,100)==0
        fprintf("Epoch %d | Train %.4e | Val %.4e\n",epoch,train_loss(epoch),val_loss(epoch));
    end
end

%% PREDICTIONS (TRAIN / VAL / TEST)

% TRAIN
Xtr_dl = dlarray(Xtr,'CB');
h_pred_tr = extractdata(forward(net,Xtr_dl));
theta_pred_tr = soil_moisture_func(h_pred_tr);

% VALIDATION
Xva_dl = dlarray(Xva,'CB');
h_pred_va = extractdata(forward(net,Xva_dl));
theta_pred_va = soil_moisture_func(h_pred_va);

% TEST
Xte_dl = dlarray(Xte,'CB');
h_pred_te = extractdata(forward(net,Xte_dl));
theta_pred_te = soil_moisture_func(h_pred_te);

%% SURFACE
z_test = Xte(2,:);
nodes = 26;

%% TRAIN SURFACE
Ntr = length(htr);
mask_tr = false(1, Ntr);
mask_tr(1:nodes:end) = true;

%% VAL SURFACE
Nva = length(hva);
mask_va = false(1, Nva);
mask_va(1:nodes:end) = true;

%% TEST SURFACE
Nte = length(hte);
mask_te = false(1, Nte);
mask_te(1:nodes:end) = true;
%% TRAIN
h_tr_s = htr(mask_tr);
h_pred_tr_s = h_pred_tr(mask_tr);

theta_tr_s = thtr(mask_tr);
theta_pred_tr_s = theta_pred_tr(mask_tr);

%% VAL
h_va_s = hva(mask_va);
h_pred_va_s = h_pred_va(mask_va);

theta_va_s = thva(mask_va);
theta_pred_va_s = theta_pred_va(mask_va);

%% TEST
h_te_s = hte(mask_te);
h_pred_te_s = h_pred_te(mask_te);

theta_te_s = thte(mask_te);
theta_pred_te_s = theta_pred_te(mask_te);

R2 = @(y,yhat) 1 - sum((y - yhat).^2) / sum((y - mean(y)).^2);

%% TRAIN
R2_h_train = R2(h_tr_s(:), h_pred_tr_s(:));
R2_theta_train = R2(theta_tr_s(:), theta_pred_tr_s(:));

%% VALIDATION
R2_h_val = R2(h_va_s(:), h_pred_va_s(:));
R2_theta_val = R2(theta_va_s(:), theta_pred_va_s(:));

%% TEST
R2_h_test = R2(h_te_s(:), h_pred_te_s(:));
R2_theta_test = R2(theta_te_s(:), theta_pred_te_s(:));
fprintf("\n===== SURFACE R2 RESULTS =====\n")
fprintf("Train   -> h: %.4f | theta: %.4f\n", R2_h_train, R2_theta_train)
fprintf("Val     -> h: %.4f | theta: %.4f\n", R2_h_val, R2_theta_val)
fprintf("Test    -> h: %.4f | theta: %.4f\n", R2_h_test, R2_theta_test)
%% PLOTS
time_te = time(test_idx);
time_te_s = time_te(mask_te);
figure
plot(time_te_s, h_te_s,'k','LineWidth',2)
hold on
plot(time_te_s, h_pred_te_s,'r','LineWidth',1.5)
legend("Actual","Predicted")
title("TEST Surface h")
xlabel("Time")
ylabel("h")
grid on

figure
plot(time_te_s, theta_te_s,'k','LineWidth',2)
hold on
plot(time_te_s, theta_pred_te_s,'r','LineWidth',1.5)
legend("Actual","Predicted")
title("TEST Surface theta")
xlabel("Time step")
ylabel("theta")
grid on

figure
plot(train_loss)
hold on
plot(val_loss)
legend("Train","Validation")
title("Loss")

% figure
% plot(h_surface_true,'k','LineWidth',2)
% hold on
% plot(h_surface_pred,'r')
% legend("Actual","Predicted")
% title("Surface h")
% 
% figure
% plot(theta_surface_true,'k','LineWidth',2)
% hold on
% plot(theta_surface_pred,'r')
% legend("Actual","Predicted")
% title("Surface theta")
%% LOSS FUNCTION
function [loss,grad]=modelLoss(net,X,theta_true,h_true,I_scale,I_shift,T_max,Z_max)
global Ks Kc ET0 zr alpha

t_n = X(1,:);
z_n = X(2,:);
I_n = X(3,:);

I = I_n * I_scale + I_shift;

h = forward(net,X);   
h_t  = dlgradient(sum(h), t_n, 'EnableHigherDerivatives', true) / T_max;
h_z  = dlgradient(sum(h), z_n, 'EnableHigherDerivatives', true) / Z_max;
h_zz = dlgradient(sum(h_z), z_n, 'EnableHigherDerivatives', true) / Z_max;

C = C_func(h);
K = K_func(h);

dKdh = dlgradient(sum(K),h);

ET = (alpha*Kc*ET0/zr);
theta = soil_moisture_func(h);

loss_h = mean((h - h_true).^2);
loss_theta = mean((theta - theta_true).^2);

loss_data = loss_theta;
% display(loss_data);
% disp(loss_data);
res = C.*h_t - (K.*h_zz + dKdh.*h_z.*(h_z+1)) + ET;
loss_pde = mean(res.^2);
% display(loss_pde);
% disp(loss_pde);
nodes = 26;
N = size(X,2);

top_mask = false(1, N);
bottom_mask = false(1, N);

top_mask(1:nodes:end) = true;
bottom_mask(nodes:nodes:end) = true;

loss_bc_top = mean((h_z(top_mask) + 1 + I(top_mask)./K(top_mask)).^2);
% display(loss_bc_top);
loss_bc_bottom = mean(h_z(bottom_mask).^2);
% display(loss_bc_bottom);

w_data = 5;
w_pde = 1e11;
w_bc   = 1e-7;

loss = w_data*loss_data + ...
       w_pde*loss_pde + ...
       w_bc*(loss_bc_top + loss_bc_bottom);

grad = dlgradient(loss,net.Learnables);
end
function K_val = K_func(h)

global Ks alpha n

% Precompute common terms
term1 = (-alpha .* h).^n;                 
term2 = 1 + term1;
term3 = term2.^(-1 + 1/n);                
term4 = term3.^(1/2);                     

% Inner part
term5 = term3.^(n / (n - 1));             
term6 = 1 - term5;
term7 = term6.^(1 - (1/n));               

term8 = 1 - term7;
term9 = term8.^2;                         

% Final
K_val = Ks .* term4 .* term9;             

end
function C_val = C_func(h)
    % Function to compute c(h) based on the given equation
    global theta_s theta_r alpha n
    
    % Compute the individual terms
    term1 = (theta_s - theta_r) * alpha * n * (1 - 1/n);  % First part of the equation
    term2 = (-alpha .* h).^(n - 1);                          % (-alpha * h)^(n-1)
    term3 = (1 + (-alpha .* h).^n).^((1/n) - 2);              % [1 + (-alpha * h)^n]^(1/n-2)
    
    % Final c(h) value
    C_val = term1 .* term2 .* term3;
end
function theta_h_value = soil_moisture_func(h)
    % Computes soil moisture content θ(h) given capillary potential h
    
    global theta_s theta_r alpha n
    
    % Compute the moisture content
    term1 = (theta_s - theta_r) .* (1 ./ (1 + (-alpha .* h).^n)).^(1 - (1/n));
    term2 = theta_r;

    % Small Gaussian noise for each element in h
    % noise = randn(size(h)) * 1e-10;  % Generate noise of the same size as h

    % Add noise while ensuring moisture stays within physical limits [theta_r, theta_s]
    theta_h_value = term1 + term2;
end