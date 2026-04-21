#include "ControlState.h"
#include <iostream>
#include "MathPre.h"

#include <pinocchio/algorithm/kinematics.hpp>
#include <pinocchio/algorithm/frames.hpp>
#include <pinocchio/algorithm/jacobian.hpp>
#include <pinocchio/parsers/urdf.hpp>
#include <pinocchio/spatial/explog.hpp>

ControlState::ControlState() { 
    frame_id_ = 0;
    is_tracking = false;
}

// =========================================================================
// 1. URDF Loading (Retained from original)
// =========================================================================
bool ControlState::loadUrdf(const std::string& urdf_path, const std::string& frame_name) {
    try {
        pinocchio::urdf::buildModel(urdf_path, model);
        data_ptr = std::make_unique<pinocchio::Data>(model);
        
        if (model.existFrame(frame_name)) {
            frame_id_ = model.getFrameId(frame_name);
            std::cout << "[ControlState] URDF Loaded. Frame ID: " << frame_id_ << std::endl;
        } else {
            frame_id_ = 0; 
        }
        return true;
    } catch (const std::exception& e) {
        std::cerr << "[ControlState] URDF Load Error: " << e.what() << std::endl;
        return false;
    }
}

// =========================================================================
// 2. Joint Angle Unwrapping (Retained from original)
// =========================================================================
Eigen::VectorXd ControlState::unwrapJointAngles(const Eigen::VectorXd& q_raw, const Eigen::VectorXd& q_prev) {
    Eigen::VectorXd q_unwrapped(q_raw.size());
    
    for (int i = 0; i < q_raw.size(); ++i) {
        // 1. Calculate raw difference
        double diff = q_raw(i) - q_prev(i);
        
        // 2. Obtain the shortest path deviation in [-PI, PI] utilizing the periodicity of atan2(sin, cos)
        double shortest_diff = std::atan2(std::sin(diff), std::cos(diff));
        
        // 3. Accumulate to the historical continuous state
        q_unwrapped(i) = q_prev(i) + shortest_diff;
    }
    
    return q_unwrapped;
}

// =========================================================================
// 3. Initialization with SE(3) Pose
// =========================================================================
void ControlState::init(const BaseParam& params, const Eigen::VectorXd& initial_q) {
    int n = params.num_dof;
    int m = params.task_dof;

    if (!this->loadUrdf(params.urdf_path, params.ee_frame_name)) {
        std::cerr << "[ControlState] FATAL: Could not load URDF or find Frame: " << params.ee_frame_name << std::endl;
        return;
    }
    
    q = initial_q;
    q_dot = Eigen::VectorXd::Zero(n);
    
    twist = Eigen::VectorXd::Zero(m);
    twist_ref = Eigen::VectorXd::Zero(m);
    
    J = Eigen::MatrixXd::Zero(m, n);
    J_T = Eigen::MatrixXd::Zero(n, m);
    
    if (!data_ptr) {
        std::cerr << "[ControlState] Error: Failed to init due to URDF load failure." << std::endl;
        return;
    }
    
    // Initial kinematics update (Now extracting full SE3 Pose and Spatial Twist)
    MathPre::updateKinematics(model, *data_ptr, this->q, this->q_dot, frame_id_, params.task_dof, this->pose, this->twist, this->J);
    this->J_T = this->J.transpose();

    this->pose_ref = this->pose;
    this->pose_start = this->pose;
    this->pose_goal = this->pose;
    this->traj_duration = params.traj_duration;
    this->traj_time = 0.0;
}

// =========================================================================
// 4. Real-time Kinematics Update
// =========================================================================
void ControlState::update(const Eigen::VectorXd& measured_q, const Eigen::VectorXd& measured_dq, int task_dof) {
    if (!data_ptr) return;
    
    this->q = unwrapJointAngles(measured_q, this->q);
    this->q_dot = measured_dq;
    
    MathPre::updateKinematics(model, *data_ptr, this->q, this->q_dot, frame_id_, task_dof, this->pose, this->twist, this->J);
    this->J_T = this->J.transpose();
}

// =========================================================================
// 5. Target Setting
// =========================================================================
void ControlState::setTargetGoal(const pinocchio::SE3& goal_pose, double duration) {
    pose_start = pose_ref; 
    pose_goal = goal_pose;
    traj_duration = duration;
    traj_time = 0.0;
    is_tracking = true;
}

// =========================================================================
// 6. Trajectory Interpolation (Translation: Poly5, Rotation: SLERP)
// =========================================================================
void ControlState::updateTrajectory(double dt) {
    if (!is_tracking) {
        twist_ref.setZero();
        return;
    }
    traj_time += dt;
    if (traj_time >= traj_duration) {
        traj_time = traj_duration;
        is_tracking = false;
        pose_ref = pose_goal;
        twist_ref.setZero();
        return;
    }

    double tau = traj_time / traj_duration;
    double tau2 = tau * tau; double tau3 = tau2 * tau;
    double tau4 = tau3 * tau; double tau5 = tau4 * tau;
    
    double s = 10.0 * tau3 - 15.0 * tau4 + 6.0 * tau5;
    double s_dot = (30.0 * tau2 - 60.0 * tau3 + 30.0 * tau4) / traj_duration;

    // 1. Interpolate Translation (Minimum Jerk)
    pose_ref.translation() = pose_start.translation() + (pose_goal.translation() - pose_start.translation()) * s;
    
    // 2. Interpolate Rotation
    Eigen::Vector3d omega = pinocchio::log3(pose_goal.rotation() * pose_start.rotation().transpose());
    pose_ref.rotation() = pinocchio::exp3(s * omega) * pose_start.rotation();
    
    
    // 3. Compute Reference Twist (Linear & Angular Velocity)
    int m = twist_ref.size();
    if (m >= 3) {
        // Linear velocity
        twist_ref.head<3>() = (pose_goal.translation() - pose_start.translation()) * s_dot;
    }
    if (m == 6) {
        // Angular velocity: Logarithmic map gives the angular error axis * angle
        twist_ref.tail<3>() = omega * s_dot;
    }
}