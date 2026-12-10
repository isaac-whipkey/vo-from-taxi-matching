clear; close all; clc
step = 1;

vo = readtable("data/vo_step" + step + ".csv");
tr = readtable("data/truth_step" + step + ".csv");
[~, i] = ismember(vo.frame_t, tr.frame_t);    % match rows by frame
tr = tr(i,:);

F  = readmatrix("data/frames.csv");
ft = @(f) interp1(F(:,1), F(:,2), f);               % GPS seconds of week

dt    = ft(vo.frame_tk) - ft(vo.frame_t);           % real time between the two images
scale = (step/30) ./ dt;                            % main.py assumed step/30 seconds
vo.speed_kmh = vo.speed_kmh .* scale;
vo.yaw_dps   = vo.yaw_dps   .* scale;

time = (ft(vo.frame_t) + ft(vo.frame_tk))/2 - ft(vo.frame_t(1));   % interval midpoint, s
dv   = vo.speed_kmh - tr.speed_kmh;
dyaw = vo.yaw_dps   - tr.yaw_dps;

%% 1. Speed
figure
plot(time, vo.speed_kmh, "LineWidth", 1); hold on
plot(time, tr.speed_kmh, "Color", [1 0.5 0], "LineWidth", 1)
grid on; xlabel("Time (s)"); ylabel("Speed (km/h)")
legend("Camera", "Truth"); title("Speed, step " + step)

%% 2. Yaw rate
figure
plot(time, vo.yaw_dps, "LineWidth", 1); hold on
plot(time, tr.yaw_dps, "Color", [1 0.5 0], "LineWidth", 1)
grid on; xlabel("Time (s)"); ylabel("Yaw rate (deg/s, pos. = right)")
legend("Camera", "Truth"); title("Yaw rate, step " + step)

%% 3. Errors (camera - truth)
figure
tiledlayout(2,1)
ax1 = nexttile;
plot(time, dv); yline(0, "r"); grid on
ylabel("Speed error (km/h)"); title("Camera - truth, step " + step)
ax2 = nexttile;
plot(time, dyaw); yline(0, "r"); grid on
ylabel("Yaw rate error (deg/s)"); xlabel("Time (s)")
linkaxes([ax1 ax2], "x")