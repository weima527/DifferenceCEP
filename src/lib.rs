use pgrx::prelude::*;
use tch:{Tensor, Kind, Device};

::pgrx::pg_module_magic!(name, version);

#[pg_extern]
fn check_diff_engine() -> String {
    // init simple tensor matrix 2x2
    let t = Tensor::of_slice(&[1.0f32, 2.0, 3.0, 4.0]).view([2, 2]);

    // execute the matrix dot
    let result = t.matmul(&t);

    // sigmod CEP
    let activation = result.sigmoid();


    // return the string
    format!("Diff-CEP Engine is Online!\nInput:\n{:?}\nResult (MatMul):\n{:?}\nActivation (Sigmoid):\n{:?}",
        t, result, activation)
}

#[cfg(any(test, feature = "pg_test"))]
#[pg_schema]
mod tests {
    use pgrx::prelude::*;

    #[pg_test]
    fn test_hello_diffCEP() {
        assert_eq!("Hello, diffCEP", crate::hello_diffCEP());
    }

}

/// This module is required by `cargo pgrx test` invocations.
/// It must be visible at the root of your extension crate.
#[cfg(test)]
pub mod pg_test {
    pub fn setup(_options: Vec<&str>) {
        // perform one-off initialization when the pg_test framework starts
    }

    #[must_use]
    pub fn postgresql_conf_options() -> Vec<&'static str> {
        // return any postgresql.conf settings that are required for your tests
        vec![]
    }
}
