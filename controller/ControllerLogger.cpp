#include "ControllerLogger.h"
#include <fstream>
#include <iostream>
#include <pinocchio/spatial/explog.hpp> // Required for log3 operation

// Include the plotting library
#include "matplotlibcpp.h" 
namespace plt = matplotlibcpp;

ControllerLogger::ControllerLogger() {}

void ControllerLogger::init(int expected_steps) {
    log_buffer.reserve(expected_steps);
    log_buffer.clear();
}

void ControllerLogger::logStep(double t, const Eigen::VectorXd& tau, const ControlState& state, const EnergyTank& tank) {
    LogData data;
    data.time = t;
    data.tau = tau;
    
    // Retrieve task space dimensions
    int task_dof = state.twist.size(); 
    data.x = Eigen::VectorXd::Zero(task_dof);
    data.x_ref = Eigen::VectorXd::Zero(task_dof);

    // 1. Extract Translation [X, Y, Z] in meters
    if (task_dof >= 3) {
        data.x.head<3>() = state.pose.translation();
        data.x_ref.head<3>() = state.pose_ref.translation();
    }
    
    // 2. Extract Orientation via Rotation Vector (Lie Algebra so(3))
    // This avoids all Euler angle jump issues and gimbal lock
    if (task_dof == 6) {
        data.x.tail<3>() = pinocchio::log3(state.pose.rotation());
        data.x_ref.tail<3>() = pinocchio::log3(state.pose_ref.rotation());
    }
    
    // 3. Store Energy and Safety states
    data.T = tank.T; 
    data.U = tank.U_total; 
    data.E_tank = tank.E_tank;
    
    data.lambda = tank.lambda; 
    data.gamma = tank.gamma; 
    data.beta = tank.beta;

    data.P_task = tank.P_task;
    data.P_task_prime = tank.P_task_prime;
    data.P_motion = tank.P_motion;
    
    log_buffer.push_back(data);
}

bool ControllerLogger::saveToTXT(const std::string& filename) {
    std::ofstream file(filename);
    if (!file.is_open()) return false;
    if (log_buffer.empty()) return false;

    int num_dof = log_buffer[0].tau.size();
    int task_dof = log_buffer[0].x.size();

    file << "time\t";
    for(int i = 0; i < num_dof; i++) file << "tau_" << i+1 << "\t";
    for(int i = 0; i < task_dof; i++) file << "x_" << i+1 << "\tx_ref_" << i+1 << "\t";
    file << "T\tU\tE_tank\tlambda\tgamma\tbeta\tP_task\tP_task_prime\tP_motion\n";

    for (const auto& d : log_buffer) {
        file << d.time << "\t";
        for(int i = 0; i < num_dof; i++) file << d.tau(i) << "\t";
        for(int i = 0; i < task_dof; i++) file << d.x(i) << "\t" << d.x_ref(i) << "\t";
        file << d.T << "\t" << d.U << "\t" << d.E_tank << "\t"
             << d.lambda << "\t" << d.gamma << "\t" << d.beta << "\t"
             << d.P_task << "\t" << d.P_task_prime << "\t" << d.P_motion << "\n";
    }
    file.close();
    return true;
}

void ControllerLogger::plot() {
    if (log_buffer.empty()) return;

    int num_dof = log_buffer[0].tau.size();
    int task_dof = log_buffer[0].x.size();

    // Define dimension labels
    std::vector<std::string> dim_labels;
    if (task_dof == 6) {
        dim_labels = {"X [m]", "Y [m]", "Z [m]", "RotVec X [rad]", "RotVec Y [rad]", "RotVec Z [rad]"};
    } else {
        dim_labels = {"X", "Y", "Z"};
    }

    // Unpack log buffer into vectors
    std::vector<double> t, T, U, E_tank, lam, gam, bet, P_task, P_task_prime, P_motion;
    std::vector<std::vector<double>> tau(num_dof), x(task_dof), x_ref(task_dof);

    for (const auto& d : log_buffer) {
        t.push_back(d.time);
        for(int i = 0; i < num_dof; i++) tau[i].push_back(d.tau(i));
        for(int i = 0; i < task_dof; i++) {
            x[i].push_back(d.x(i));
            x_ref[i].push_back(d.x_ref(i));
        }
        T.push_back(d.T); U.push_back(d.U); E_tank.push_back(d.E_tank);
        lam.push_back(d.lambda); gam.push_back(d.gamma); bet.push_back(d.beta);
        P_task.push_back(d.P_task); P_task_prime.push_back(d.P_task_prime); P_motion.push_back(d.P_motion);
    }

    plt::figure_size(1200, 800);

    // =========================================================
    // 1. Position Tracking Plot
    // =========================================================
    plt::clf(); 
    for(int i = 0; i < 3; i++) {
        plt::named_plot(dim_labels[i] + " Ref", t, x_ref[i], "--");
        plt::named_plot(dim_labels[i] + " Act", t, x[i], "-");
    }
    plt::ylabel("Position [m]");
    plt::legend(); plt::grid(true); plt::title("Trajectory Tracking - Translation");
    plt::save("01_trajectory_tracking_pos.pdf");

    // =========================================================
    // 2. Orientation Tracking Plot (Rotation Vector)
    // =========================================================
    if (task_dof == 6) {
        plt::clf(); 
        for(int i = 3; i < 6; i++) {
            plt::named_plot(dim_labels[i] + " Ref", t, x_ref[i], "--");
            plt::named_plot(dim_labels[i] + " Act", t, x[i], "-");
        }
        plt::ylabel("Rotation Vector Component [rad]");
        plt::legend(); plt::grid(true); plt::title("Trajectory Tracking - Orientation (so3)");
        plt::save("01_trajectory_tracking_ori.pdf");
    }

    // =========================================================
    // 3. Command Torques Plot
    // =========================================================
    plt::clf();
    for(int i = 0; i < num_dof; i++) plt::named_plot("Joint " + std::to_string(i+1), t, tau[i]);
    plt::ylabel("Torque [Nm]");
    plt::legend(); plt::grid(true); plt::title("Motor Command Torques");
    plt::save("02_control_torques.pdf");

    // =========================================================
    // 4. System Energies Plot
    // =========================================================
    plt::clf();
    plt::named_plot("E_tank", t, E_tank, "g-");
    plt::named_plot("Kinetic (T)", t, T, "m-");
    plt::named_plot("Potential (U)", t, U, "c-");
    plt::ylabel("Energy [J]");
    plt::legend(); plt::grid(true); plt::title("System Energy Analysis");
    plt::save("03_system_energies.pdf");

    // =========================================================
    // 5. Safety & Power Dynamics Plots
    // =========================================================
    plt::clf();
    plt::named_plot("Lambda", t, lam, "b-");
    plt::named_plot("Gamma", t, gam, "r-");
    plt::named_plot("Beta", t, bet, "k-");
    plt::ylabel("Scaling Factors");
    plt::legend(); plt::grid(true); plt::title("Energy Tank Scaling Factors");
    plt::save("04_safety_factors.pdf");

    plt::clf();
    plt::named_plot("P_task", t, P_task, "r--");
    plt::named_plot("P_motion", t, P_motion, "g-");
    plt::ylabel("Power [W]");
    plt::legend(); plt::grid(true); plt::title("Power Flow Analysis");
    plt::save("05_power_dynamics.pdf");
}