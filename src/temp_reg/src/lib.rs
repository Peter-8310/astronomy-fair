use pyo3::prelude::*;

mod pid;

#[pymodule]
fn pid_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<pid::PID>()?;
    Ok(())
}