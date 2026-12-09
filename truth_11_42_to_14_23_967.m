% Truth for frames 21060-25919 of 2026-03-20_video_blackfly.mp4
clear; close all; clc

startFrame = 21060;          % 0-based, inclusive (same as main.py)
endFrame   = 25920;          % exclusive
steps      = [1 5];

%% Read CSV (data rows only; skips header and footer)
L = readlines("data/2026-03-20.csv");
D = str2double(split(L(startsWith(L, "2410,")), ","));

t    = D(:,2) - D(1,2);                     % s since first row
xyz  = D(:,9:11);                           % ECEF position, m
vxyz = D(:,15:17);                          % ECEF velocity, m/s
hdg  = rad2deg(unwrap(deg2rad(D(:,21))));   % deg, clockwise from north

% Video frame number -> seconds since the first CSV row
F = readmatrix("data/frames.csv");        % columns: frame, GPS seconds of week
frameTime = @(f) interp1(F(:,1), F(:,2), f) - D(1,2);

%% ECEF -> local East/North, origin at the first frame
p0  = interp1(t, xyz, frameTime(startFrame), "pchip");
lon = atan2(p0(2), p0(1));
lat = atan2(p0(3), hypot(p0(1), p0(2)) * (1 - 6.69437999e-3));    % WGS84

R = [-sin(lon)            cos(lon)           0;           % East
     -sin(lat)*cos(lon)  -sin(lat)*sin(lon)  cos(lat)];   % North

en    = (xyz - p0) * R.';                   % m
speed = vecnorm(vxyz * R.', 2, 2) * 3.6;    % horizontal speed, km/h

%% Trajectory
frames = (startFrame:endFrame-1).';
traj   = interp1(t, en, frameTime(frames), "pchip");

figure
plot(traj(:,1), traj(:,2), "LineWidth", 1.5); hold on
plot(traj(1,1),   traj(1,2),   "go", "MarkerFaceColor", "g")
plot(traj(end,1), traj(end,2), "rs", "MarkerFaceColor", "r")
axis equal; grid on
xlabel("East (m)"); ylabel("North (m)"); title("Trajectory")
legend("Path", "Start", "End", "Location", "best")

%% Speed and yaw rate for each frame pair (t, t+step)
figure
tiledlayout(2,1)
axSpeed = nexttile; hold on; grid on; ylabel("Speed (km/h)")
axYaw   = nexttile; hold on; grid on; ylabel("Yaw rate (deg/s, + = right)")
xlabel("Frame t")

for step = steps
    f  = (startFrame : step : endFrame-step-1).';   % same pairs as main.py
    t1 = frameTime(f);
    t2 = frameTime(f + step);

    v   = interp1(t, speed, (t1 + t2)/2, "pchip");
    yaw = (interp1(t, hdg, t2, "pchip") - interp1(t, hdg, t1, "pchip")) ./ (t2 - t1);

    plot(axSpeed, f, v,   "DisplayName", "step " + step)
    plot(axYaw,   f, yaw, "DisplayName", "step " + step)

    T = table(f, f + step, v, yaw, ...
        'VariableNames', {'frame_t', 'frame_tk', 'speed_kmh', 'yaw_dps'});
    writetable(T, "data/truth_step" + step + ".csv")
end
legend(axSpeed); legend(axYaw)