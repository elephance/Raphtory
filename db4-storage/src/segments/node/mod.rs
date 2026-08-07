pub mod entry;
// The borrowed spine. Not `cfg`'d on the twizzler feature: it is a plain
// representation with no substrate in it, and compiling it on both arms is what
// keeps the stock gate honest about it.
pub mod mapped;
pub mod segment;
