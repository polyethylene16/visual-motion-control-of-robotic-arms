#include "RobotControlkeba.h"
#include <math.h>
#include <string.h>


//1.关节角-》齐次变换矩阵
//2.齐次变换矩阵-》ZYX笛卡尔位姿
//3.笛卡尔位姿-》齐次变换矩阵
//4.齐次变换矩阵求逆解-》关节角

 


void matrixMultiply4x4_optimized(const double A[4][4], const double B[4][4], double C[4][4])
{
	for (int i = 0; i < 4; i++)
	{
		for (int j = 0; j < 4; j++)
		{
			C[i][j] = A[i][0] * B[0][j] +
				A[i][1] * B[1][j] +
				A[i][2] * B[2][j] +
				A[i][3] * B[3][j];
		}

	}
}
double max(double x, double y)
{
	if (x >= y)
		return x;
	else
		return y;
}
int abs(int x)
{
	if (x >= 0)
		return x;
	else
		return -x;
}
double abs2(double* x)
{
	double x1;
	x1 = *x;
	if (x1 >= 0)
		return x1;
	else
		return -x1;
}


EulerAngles2 JnttoZYX(double J0,double J1,double J2,double J3,double J4,double J5)
{
	double targetTM[4][4]={0};
	double jntPos[6]={0};
	jntPos[0] = J0;
	jntPos[1] = J1;
	jntPos[2] = J2;
	jntPos[3] = J3;
	jntPos[4] = J4;
	jntPos[5] = J5;
	for(int i=0;i<6;i++)
	{
		jntPos[i] = jntPos[i]*M_PI/180.F;
	}
	TrasMatrix_SingleCal_SDH(targetTM, jntPos);
	return rotationMatrixToEulerXYZ(targetTM);
}

//ZYX位姿输入角度为角度制   当前关节角输入为角度制
JntAngle ZYXtoJntAngle(EulerAngles2 ZYXpose , JntAngle jntangle_now)
{
	double T[4][4] = {0};
	//转换弧度制
    ZYXpose.roll = ZYXpose.roll*M_PI/180.F;
	ZYXpose.pitch = ZYXpose.pitch*M_PI/180.F;
	ZYXpose.yaw = ZYXpose.yaw*M_PI/180.F;

	//ZYX位姿转齐次矩阵
	pose_to_transform(ZYXpose.X, ZYXpose.Y, ZYXpose.Z,ZYXpose.roll, ZYXpose.pitch, ZYXpose.yaw, T);
	//逆解
	double itheta[8][6] = {0};
	double T06[4][4] = {0};
	double S5 = 0;
	ikine_simplify(T, itheta, T06, &S5);
	//选取最优关节角组合
	double itheta_last[6] = {0};
	itheta_last[0] = jntangle_now.J0;
	itheta_last[1] = jntangle_now.J1;
	itheta_last[2] = jntangle_now.J2;
	itheta_last[3] = jntangle_now.J3;
	itheta_last[4] = jntangle_now.J4;
	itheta_last[5] = jntangle_now.J5;
	for(int i=0;i<6;i++)
	{
		itheta_last[i] = itheta_last[i]*M_PI/180.F;
	}
	double itheta_now[6]={0};
	choose_theta(itheta, itheta_last, itheta_now);
	//输出关节角转换角度制
	for (int i = 0; i < 6; i++)
	{
		itheta_now[i] = itheta_now[i] * 180.f / M_PI;
	}
	JntAngle result_angle;
	result_angle.J0 = itheta_now[0];
	result_angle.J1 = itheta_now[1];
	result_angle.J2 = itheta_now[2];
	result_angle.J3 = itheta_now[3];
	result_angle.J4 = itheta_now[4];
	result_angle.J5 = itheta_now[5];


return result_angle;

}


//机器人正运动学  关节角-》齐次变换矩阵
void TrasMatrix_SingleCal_SDH(double targetTM[4][4], double jntPos[6])
{
	double targetTMtemp[4][4][6] = { 0 };
	double targetTM_temp[4][4] = { 0 };


	double dh_par[6][4] = {
	{  0,     1.570796326794896 ,0.1635,0 },
	{ -0.6225,0                 ,0     ,0 },
	{ -0.5580,0                 ,0     ,0 },
	{  0     ,1.570796326794896 ,0.1645,0 },
	{  0,    -1.570796326794896 ,0.1195,0 },
	{  0,0 ,0.1175,0 }
	};

	//double dh_par[6][4] = {
	//	{ 0, 1.570796326794896, 0.1635, 0 },
	//	{ -0.6225, 0, 0, 0 },
	//	{ -0.5580, 0, 0, 0},
	//	{ 0, 1.570796326794896, -0.1645, 0},
	//	{ 0, 1.570796326794896, 0.1195, 0},
	//	{ 0, 0, 0.1175, 0 }
	//}; // a alpha  d theta


	/*jntPos[1] = jntPos[1] - 1.570796326794896;
	jntPos[3] = jntPos[3] - 1.570796326794896;*/
	//jntPos[2] = jntPos[2] ;
	/*jntPos[2] = jntPos[2] + 1.570796326794896;
	jntPos[3] = jntPos[3] + 1.570796326794896;*/


	for (int i = 0; i < 6; i++)
	{
		dh_par[i][3] = dh_par[i][3] + jntPos[i];
	}

	for (int i = 0; i < 6; i++)
	{
		targetTMtemp[0][0][i] = cos(dh_par[i][3]);
		targetTMtemp[0][1][i] = -sin(dh_par[i][3]) * cos(dh_par[i][1]);
		targetTMtemp[0][2][i] = sin(dh_par[i][3]) * sin(dh_par[i][1]);
		targetTMtemp[0][3][i] = cos(dh_par[i][3]) * dh_par[i][0];

		targetTMtemp[1][0][i] = sin(dh_par[i][3]);
		targetTMtemp[1][1][i] = cos(dh_par[i][3]) * cos(dh_par[i][1]);
		targetTMtemp[1][2][i] = -cos(dh_par[i][3]) * sin(dh_par[i][1]);
		targetTMtemp[1][3][i] = sin(dh_par[i][3]) * dh_par[i][0];

		targetTMtemp[2][0][i] = 0;
		targetTMtemp[2][1][i] = sin(dh_par[i][1]);
		targetTMtemp[2][2][i] = cos(dh_par[i][1]);
		targetTMtemp[2][3][i] = dh_par[i][2];

		targetTMtemp[3][0][i] = 0;
		targetTMtemp[3][1][i] = 0;
		targetTMtemp[3][2][i] = 0;
		targetTMtemp[3][3][i] = 1;
	}

	// 初始化 targetTM 为单位矩阵
	for (int i = 0; i < 4; i++) {
		for (int j = 0; j < 4; j++) {
			if (i == j)
			{
				targetTM_temp[i][j] = 1;
			}
			else
			{
				targetTM_temp[i][j] = 0;
			}
			//cout << targetTM[i][j] << "   ";
		}
		//cout << endl;
	}

	// 逐个相乘变换矩阵
	for (int i = 0; i < 6; i++)
	{
		double temp[4][4] = { 0 };

		for (int k = 0; k < 4; k++)
		{
			for (int l = 0; l < 4; l++)
			{
				temp[k][l] = targetTMtemp[k][l][i];
				//cout << temp[k][l] << "   ";
			}
			//cout << endl;
		}

		matrixMultiply4x4_optimized(targetTM_temp, temp, targetTM);

		for (int i = 0; i < 4; i++)
		{
			for (int j = 0; j < 4; j++)
			{
				targetTM_temp[i][j] = targetTM[i][j];
			}
		}
	}
}


//齐次变换矩阵-》ZYX笛卡尔位姿
EulerAngles2 rotationMatrixToEulerXYZ(double T_next[4][4]) 
{
	EulerAngles2 angles;

	double pitch, yaw, roll;

	// 提取旋转矩阵元素（行优先）
	double r11 = T_next[0][0];
	double r12 = T_next[0][1];
	double r13 = T_next[0][2];
	double r21 = T_next[1][0];
	double r22 = T_next[1][1];
	double r23 = T_next[1][2];
	double r31 = T_next[2][0];
	double r32 = T_next[2][1];
	double r33 = T_next[2][2];

	// 计算pitch（绕Y轴转角）
	double sin_pitch = -r31;
	double cos_pitch_sq = 1.0 - sin_pitch * sin_pitch; // 等价于 r11^2 + r21^2
	// 为避免数值误差，使用 sqrt(r11^2 + r21^2) 更稳定
	double cos_pitch = sqrt(r11 * r11 + r21 * r21);

	// 判断奇异：当cos_pitch接近0时，pitch接近±90°
	const double singularity_threshold = 1e-6;
	if (cos_pitch > singularity_threshold) {
		// 正常情况  beta a gama
		pitch = atan2(sin_pitch, cos_pitch);
		yaw = atan2(r21, r11);
		roll = atan2(r32, r33);
	}
	else {
		// 奇异情况：pitch 接近 ±90°
		pitch = atan2(sin_pitch, 0.0); // 结果为 ±π/2
		// 通常将 yaw 置 0，然后根据 pitch 符号求解 roll
		yaw = 0.0;
		if (pitch > 0) {
			// pitch = +90°
			roll = atan2(r12, r13);
		}
		else {
			// pitch = -90°
			roll = atan2(-r12, -r13);
		}
	}

	angles.yaw = yaw * 180 / M_PI;
	angles.pitch = pitch * 180 / M_PI;
	angles.roll = roll * 180 / M_PI;

	/*angles.roll = roll * 180 / M_PI;
	angles.yaw = yaw * 180 / M_PI;
	angles.pitch = pitch * 180 / M_PI;*/

	angles.X = T_next[0][3];
	angles.Y = T_next[1][3];
	angles.Z = T_next[2][3];
	return angles;
}

//机器人ZYX 笛卡尔位姿转换齐次变换矩阵  输入角度为弧度制
void pose_to_transform(double x, double y, double z,
	double roll, double pitch, double yaw,
	double T[4][4])
{
	double cr = cos(roll), sr = sin(roll);
	double cp = cos(pitch), sp = sin(pitch);
	double cy = cos(yaw), sy = sin(yaw);

	// 计算旋转矩阵 R = Rz(yaw) * Ry(pitch) * Rx(roll)
	T[0][0] = cy * cp;
	T[0][1] = cy * sp * sr - sy * cr;
	T[0][2] = cy * sp * cr + sy * sr;
	T[1][0] = sy * cp;
	T[1][1] = sy * sp * sr + cy * cr;
	T[1][2] = sy * sp * cr - cy * sr;
	T[2][0] = -sp;
	T[2][1] = cp * sr;
	T[2][2] = cp * cr;

	// 平移部分
	T[0][3] = x;
	T[1][3] = y;
	T[2][3] = z;

	// 最后一行齐次坐标
	T[3][0] = 0.0;
	T[3][1] = 0.0;
	T[3][2] = 0.0;
	T[3][3] = 1.0;
}



void ikine_simplify(double T_goat[4][4], double itheta[8][6], double T06[4][4],  double* S5)
{
	double a2 = -0.6225;
	double a3 = -0.5580;
	double d1 = 0.1635;
	double d4 = 0.1645;
	double d5 = 0.1195;
	double d7 = 0.1175;

	/*double inv_T67[4][4] = {
		{1,0,0,0},
		{0,1,0,0},
		{0,0,1,-d7},
		{ 0,0,0,1}
	};*/
	double inv_T67[4][4] = {
		{1,0,0,0},
		{0,1,0,0},
		{0,0,1,-d7},
		{ 0,0,0,1}
	};

	//double T06[4][4] = { 0 };
	//T_goat近似为单位矩阵，相乘后齐次变换矩阵旋变部分不变，坐标部分变化
	//matrixMultiply4x4_optimized2(T_goat, inv_T67, T06);
	for (int i = 0; i < 4; i++)
	{
		for (int j = 0; j < 4; j++)
		{
			// 灞曞紑鍐呭眰寰幆锛屽噺灏戝惊鐜紑閿�
			T06[i][j] = T_goat[i][0] * inv_T67[0][j] +
				T_goat[i][1] * inv_T67[1][j] +
				T_goat[i][2] * inv_T67[2][j] +
				T_goat[i][3] * inv_T67[3][j];
		}

	}
	double nx = T06[0][0];
	double ox = T06[0][1];
	double ax = T06[0][2];
	double px = T06[0][3];

	double ny = T06[1][0];
	double oy = T06[1][1];
	double ay = T06[1][2];
	double py = T06[1][3];

	double nz = T06[2][0];
	double oz = T06[2][1];
	double az = T06[2][2];
	double pz = T06[2][3];

	int solution_count = 0;

	double D = px * px + py * py - d4 * d4;
	D = D > 0.F ? D : 0.F;
	//D = max(D, 0);

	// theta1的两个解
	double theta1[2] = { 0 };
	double r = sqrt(D);
	theta1[0] = atan2(py, px) - atan2(-d4, r);
	theta1[1] = atan2(py, px) - atan2(-d4, -r);

	double s5_sign[2] = { 1.f, -1.f };
	double sign_sqrt[2] = { 1.f, -1.f };

	for (int i = 0; i < 2; i++)
	{
		double th1 = theta1[i];
		double c1 = cos(th1);
		double s1 = sin(th1);

		for (int j = 0; j < 2; j++)
		{
			// 计算 theta5
			*S5 = s5_sign[j] * sqrt((-s1 * nx + c1 * ny) * (-s1 * nx + c1 * ny) + (-s1 * ox + c1 * oy) * (-s1 * ox + c1 * oy));
			double th5 = atan2(*S5, s1 * ax - c1 * ay);

			if (abs2(S5) < 0.000001)
				continue;

			// 计算 theta6
			//double th6 = atan2((-s1 * ox + c1 * oy) / S5, (s1 * nx - c1 * ny) / S5);
			double th6 = atan2((-s1 * ox + c1 * oy), (s1 * nx - c1 * ny));

			// 计算 theta234
			double S234 = -az / *S5;
			double C234 = -(c1 * ax + s1 * ay) / *S5;

			double th234 = atan2(S234, C234);


			double B1 = c1 * px + s1 * py - d5 * S234;
			double B2 = pz - d1 + d5 * C234;

			double A = -2 * B2 * a2;
			double B = 2 * B1 * a2;
			double C = B1 * B1 + B2 * B2 + a2 * a2 - a3 * a3;

			double disc = A * A + B * B - C * C;
			if (disc < 0)
				continue;
			double sqrt_disc = sqrt(disc);

			for (int k = 0; k < 2; k++)
			{
				//计算theta2
				double th2 = atan2(B, A) - atan2(C, sign_sqrt[k] * sqrt_disc);
				double s2 = sin(th2);
				double c2 = cos(th2);

				double th23 = atan2((B2 - a2 * s2) / a3, (B1 - a2 * c2) / a3);
				//double th23 = atan2((B2 - a2 * s2) , (B1 - a2 * c2) );

				//计算theta3和theta4
				double th3 = th23 - th2;
				double th4 = th234 - th23;

				if (solution_count < 8)
				{
					itheta[solution_count][0] = th1;
					itheta[solution_count][1] = th2;
					itheta[solution_count][2] = th3;
					itheta[solution_count][3] = th4;
					itheta[solution_count][4] = th5;
					itheta[solution_count][5] = th6;
					solution_count = solution_count + 1;
				}
			}
		}


	}

	//for (int i = 0; i < 8; i++)
	//{
	//	itheta[i][1] += M_PI * 0.5F;
	//	itheta[i][3] += M_PI * 0.5F;
	//}

	// 角度归一化到[-π, π]  solution_count
	for (int i = 0; i < 8; i++)
	{
		for (int j = 0; j < 6; j++)
		{
			itheta[i][j] = fmod(itheta[i][j], TWO_PI);
			if (itheta[i][j] > M_PI)
			{
				itheta[i][j] -= TWO_PI;
			}
			else if (itheta[i][j] < -M_PI)
			{
				itheta[i][j] += TWO_PI;
			}
		}
	}

}

/*
	从8组解中选取一组正确的，itheta_last上一时刻参考值，itheta_now当前解
*/
void choose_theta(double itheta[8][6], double itheta_last[6], double itheta_now[6])
{
	double delta[6] = { 0 };
	double norm_val = 0;
	double thetaNorms[8] = { 0 };
	int minIndex = 0;
	double minNorm = 0;

	for (int i = 0; i < 8; i++)
	{
		// 计算角度差值（考虑周期性）
		for (int j = 0; j < 6; j++)
		{
			double diff = itheta[i][j] - itheta_last[j];
			// 将差值映射到[-π, π)区间
			delta[j] = fmod(diff + M_PI, 2 * M_PI) - M_PI;
			//delta[j] = itheta[i][j] - itheta_last[j];
			// 计算欧几里得范数
			norm_val = norm_val + delta[j] * delta[j];

		}
		thetaNorms[i] = sqrt(norm_val);
		norm_val = 0;
	}

	// 找到最小范数及其索引
	minNorm = thetaNorms[0];
	for (int i = 1; i < 8; i++)
	{
		if (thetaNorms[i] < minNorm)
		{
			minNorm = thetaNorms[i];
			minIndex = i;
		}
	}
	// 复制选择的解
	for (int j = 0; j < 6; j++)
	{
		itheta_now[j] = itheta[minIndex][j];
	}

	
}



























