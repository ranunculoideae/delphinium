//! What the tests that run translations on the host GPU share
//! (`buffer_tests`, `render_tests`): the devices, buffers and barriers
//! ([`super::host`]).

pub(crate) use super::host::{adapter as device, buffer, transition};
