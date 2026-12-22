from .server import PracticeErp

if __name__ == "__main__":
    erp = PracticeErp(port=8099)
    print("Practice ERP:", erp.address, "(user: maker, password: demo). Ctrl+C stops it.")
    try:
        erp.serve_forever()
    except KeyboardInterrupt:
        pass
