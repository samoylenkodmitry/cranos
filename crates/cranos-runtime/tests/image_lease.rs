use cranos_runtime::image_lease::ImageLeases;

const SHOP: &str = "/vol0/cranos/images/pkg_shop.img";
const EDIT: &str = "/vol0/cranos/images/pkg_edit.img";

#[test]
fn an_install_waits_for_the_last_guest_of_its_image() {
    let mut images = ImageLeases::new();
    images.open(SHOP).unwrap();
    images.open(SHOP).unwrap();
    assert!(images.replace(SHOP, 1).unwrap_err().contains("pkg_shop.img"));
    images.close(SHOP);
    assert!(images.replace(SHOP, 1).is_err(), "one guest still reads the image");
    images.close(SHOP);
    assert!(images.replace(SHOP, 1).is_ok());
}

#[test]
fn a_guest_waits_for_the_install_of_its_image_only() {
    let mut images = ImageLeases::new();
    images.replace(SHOP, 7).unwrap();
    assert!(images.open(SHOP).unwrap_err().contains("pkg_shop.img"));
    images.open(EDIT).unwrap();
    // The refused guest holds no lease, so its close must not count.
    images.close(SHOP);
    images.end_replace(7);
    images.open(SHOP).unwrap();
    assert!(images.replace(SHOP, 1).is_err());
}

#[test]
fn a_late_end_does_not_release_the_next_install() {
    let mut images = ImageLeases::new();
    let (first, second) = (7, 9);
    images.replace(SHOP, first).unwrap();
    assert!(images.replace(EDIT, second).is_err(), "the builder serves one install at a time");
    images.end_replace(first);
    images.replace(SHOP, second).unwrap();
    images.end_replace(first);
    assert!(images.is_replacing(second) && !images.is_replacing(first));
    assert!(images.open(SHOP).is_err());
}
