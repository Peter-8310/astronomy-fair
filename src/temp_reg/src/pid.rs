#[pyo3::pyclass]
pub struct PID {
    kp:f64,
    ki:f64,
    kd:f64,
    integral:f64,
    derivative:Option<f64>,
    target:f64,
    prev_error:f64,
    max_out: Option<f64>,
    min_out: Option<f64>,
}

#[pyo3::pymethods]
impl PID{
    #[new]
    #[pyo3(signature = (kp, ki, kd, target, max_out=None, min_out=None))]
    fn new(
        kp: f64,
        ki: f64,
        kd: f64,
        target: f64,
        max_out: Option<f64>,
        min_out: Option<f64>,
    ) -> Self {
        Self {
            kp,
            ki,
            kd,
            integral: 0.0,
            derivative: None,
            target,
            prev_error: 0.0,
            max_out,
            min_out,
        }
    }

    pub fn set_target(&mut self, target:f64){
        self.target = target;        
    }

    pub fn get_error(&mut self, current:f64) -> f64 {
        self.target - current
    }

    pub fn get_integral_error(&mut self) -> f64 {
        self.integral
    }

    pub fn get_derivative_error(&mut self) -> f64{
        self.derivative.unwrap_or(0.0)
    }
    
    pub fn get_pid_error(&mut self, current:f64, dt:f64) -> f64 {

        let error = self.target - current;
        let de = error - self.prev_error;

        let p = self.kp * error;

        self.integral += error*dt;
        let i = self.ki*self.integral;

        let derivative = if dt > 0.0 { de / dt } else { 0.0 };
        let d = self.kd*derivative;
        self.derivative = Some(derivative);

        let mut out = p + i + d;

        if let Some(max) = self.max_out {
            out = out.min(max);
        } 
        if let Some(min) = self.min_out {
            out = out.max(min);
        }

        self.prev_error = error;

        out
    }

    pub fn reset(&mut self){
        self.integral = 0.0;
        self.prev_error = 0.0;
    }
}