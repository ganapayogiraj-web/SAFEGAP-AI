"""Stage 7 starter script to practice basic Python syntax for SAFEGAP AI."""


def build_startup_summary(project_name: str, target_classes: list[str], risk_levels: list[str]) -> str:
    """Return a formatted summary of target road objects and risk levels."""
    lines = [f"=== {project_name} Initialization ==="]
    lines.append(f"Target classes ({len(target_classes)}): {', '.join(target_classes)}")
    lines.append("Risk levels:")
    for index, level in enumerate(risk_levels, start=1):
        lines.append(f"  {index}. {level}")
    return "\n".join(lines)


def main() -> None:
    """Run the Stage 7 starter demonstration."""
    project_name = "SAFEGAP AI"
    target_classes = ["motorcycle", "car", "bus", "truck", "person"]
    risk_levels = ["GREEN", "BLUE", "YELLOW", "RED"]

    summary = build_startup_summary(project_name, target_classes, risk_levels)
    print(summary)


if __name__ == "__main__":
    main()
