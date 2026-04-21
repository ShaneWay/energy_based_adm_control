#ifndef CONTROL_STATE_H
#define CONTROL_STATE_H

#include <Eigen/Dense>
#include <string>
#include <memory>
#include "BaseParam.h"

#include <pinocchio/multibody/model.hpp>
#include <pinocchio/multibody/data.hpp>
#include <pinocchio/spatial/se3.hpp>

class ControlState {
public:
    // ================== Real-time Kinematic State (SE3) ==================
    pinocchio::SE3 pose;       // Actual SE3 pose
    pinocchio::SE3 pose_ref;   // Reference SE3 pose
    
    Eigen::VectorXd twist;     // Actual spatial velocity (v, w)
    Eigen::VectorXd twist_ref; // Reference spatial velocity
    
    Eigen::VectorXd q;       
    Eigen::VectorXd q_dot;   
    
    Eigen::MatrixXd J;       
    Eigen::MatrixXd J_T;     

    // ================== Trajectory Generator (SE3) ==================
    pinocchio::SE3 pose_start; 
    pinocchio::SE3 pose_goal;  
    double traj_duration;    
    double traj_time;        
    bool is_tracking;        

    // ================== Pinocchio Internal ==================
    pinocchio::Model model;
    std::unique_ptr<pinocchio::Data> data_ptr; 
    pinocchio::FrameIndex EE_FRAME_ID;

    ControlState();
    bool loadUrdf(const std::string& urdf_path, const std::string& frame_name);
    void init(const BaseParam& params, const Eigen::VectorXd& initial_q);
    void update(const Eigen::VectorXd& measured_q, const Eigen::VectorXd& measured_dq, int task_dof);

    void setTargetGoal(const pinocchio::SE3& goal_pose, double duration);
    void updateTrajectory(double dt);

private:
    int frame_id_; 
    Eigen::VectorXd unwrapJointAngles(const Eigen::VectorXd& q_raw, const Eigen::VectorXd& q_prev);
};

#endif // CONTROL_STATE_H