function irrigation_signal = build_final_irrigation(signal_library, final_length) 
[num_signals, signal_length] = size(signal_library); 
irrigation_signal = zeros(1, final_length); 
t = 1; 
while t <= final_length
    idx = randi(num_signals);
    seg = signal_library(idx,:); 
    end_t = min(t + signal_length - 1, final_length); 
    irrigation_signal(t:end_t) = seg(1:(end_t-t+1)); 
    t = end_t + 1;
end 
end