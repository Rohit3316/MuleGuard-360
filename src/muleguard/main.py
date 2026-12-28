from muleguard.config import settings


def main():
    print("=" * 55)
    print(f"Welcome to {settings.app_name}")
    print("=" * 55)

    print(f"Environment : {settings.environment}")
    print(f"Log Level   : {settings.log_level}")

    print("\nSystem Status: Initializing...")
    print("Project foundation is working successfully!")


if __name__ == "__main__":
    main()
