from kurama.tools import get_available_shinobi

@router.get("/shinobi/available")
def available_shinobi():
    return get_available_shinobi()