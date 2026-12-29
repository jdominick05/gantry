use super::super::{Fixtures, conformance_case_with_fixtures};
use crate::mock::MockHost;

#[test]
fn the_mock_passes_the_sparse_texture_case_with_the_flag_on() {
    conformance_case_with_fixtures(
        || Box::new(MockHost::new().with_sparse_textures()),
        &Fixtures::placeholders(),
        "sparse_textures_follow_its_flag",
    );
}
