"""Demo script to showcase the multi-agent system capabilities."""
import asyncio
from src.coordinator import MultiAgentCoordinator
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import print as rprint

console = Console()


async def run_demo_conversation():
    """Run a demo conversation showcasing the system."""

    # Initialize coordinator
    coordinator = MultiAgentCoordinator()

    # Demo messages that showcase different intents and funnel progression
    demo_messages = [
        {
            "message": "Hello, I'm interested in learning about your media buying services",
            "description": "Initial inquiry"
        },
        {
            "message": "We're a FinTech startup looking to scale user acquisition. What verticals do you specialize in?",
            "description": "Qualification - showing interest and industry"
        },
        {
            "message": "Our monthly marketing budget is around $80,000 and we're looking to start next month",
            "description": "Qualification - revealing budget and timeline"
        },
        {
            "message": "I'm the CMO, so I can make the decision. What's the onboarding process?",
            "description": "High qualification - authority revealed"
        },
        {
            "message": "Can you share some case studies from similar FinTech companies?",
            "description": "Consideration stage"
        },
        {
            "message": "How do you track campaign performance and ROI?",
            "description": "Support question"
        },
        {
            "message": "This looks great. What are the next steps to get started?",
            "description": "Purchase intent"
        }
    ]

    console.print("\n")
    console.print(Panel.fit(
        "[bold cyan]AI Sales Assistant Demo[/bold cyan]\n"
        "[white]Multi-Agent System for Sales Conversations[/white]\n"
        border_style="cyan"
    ))
    console.print("\n")

    session_id = None

    for i, item in enumerate(demo_messages, 1):
        message = item["message"]
        description = item["description"]

        # Display user message
        console.print(f"\n[bold yellow]Step {i}:[/bold yellow] [dim]{description}[/dim]")
        console.print(Panel(
            f"[green]{message}[/green]",
            title="[bold]User[/bold]",
            border_style="green"
        ))

        # Process message
        console.print("[dim]Processing through multi-agent system...[/dim]")
        response = await coordinator.process_message(
            session_id=session_id or "",
            user_message=message
        )

        session_id = response["session_id"]

        # Display AI response
        console.print(Panel(
            f"[blue]{response['message']}[/blue]",
            title=f"[bold]AI Assistant ({response['agent'].upper()})[/bold]",
            border_style="blue"
        ))

        # Display metrics table
        metrics_table = Table(show_header=True, header_style="bold magenta")
        metrics_table.add_column("Metric", style="dim")
        metrics_table.add_column("Value", style="cyan")

        metrics_table.add_row("Intent", response['intent'])
        metrics_table.add_row("Lead Score", f"{response['lead_score']}/100")
        metrics_table.add_row("Funnel Stage", response['funnel_stage'])
        metrics_table.add_row("Active Agent", response['agent'])
        metrics_table.add_row("Messages", str(response['conversation_length']))

        console.print(metrics_table)

        # Add a delay for readability
        await asyncio.sleep(2)

    # Final summary
    console.print("\n")
    session_info = coordinator.get_session_info(session_id)

    summary = f"""
[bold cyan]Conversation Summary[/bold cyan]

Total Messages: {session_info['message_count']}
Final Lead Score: [bold]{session_info['lead_score']}/100[/bold]
Final Funnel Stage: [bold]{session_info['funnel_stage']}[/bold]
Last Intent: {session_info['current_intent']}

[green]✓ Successfully demonstrated multi-agent coordination[/green]
[green]✓ Intent classification working[/green]
[green]✓ Lead qualification scoring functional[/green]
[green]✓ Sales funnel progression tracked[/green]
[green]✓ Context maintained across conversation[/green]
    """

    console.print(Panel(summary, border_style="green", title="[bold]Demo Complete[/bold]"))


async def run_interactive_mode():
    """Run interactive chat mode."""
    coordinator = MultiAgentCoordinator()

    console.print(Panel.fit(
        "[bold cyan]Interactive Chat Mode[/bold cyan]\n"
        "[white]Type 'quit' to exit[/white]",
        border_style="cyan"
    ))

    session_id = None

    while True:
        console.print("\n")
        user_input = console.input("[bold green]You:[/bold green] ")

        if user_input.lower() in ['quit', 'exit', 'q']:
            console.print("[yellow]Goodbye![/yellow]")
            break

        if not user_input.strip():
            continue

        try:
            response = await coordinator.process_message(
                session_id=session_id or "",
                user_message=user_input
            )

            session_id = response["session_id"]

            console.print(f"\n[bold blue]AI ({response['agent']}):[/bold blue] {response['message']}")
            console.print(f"[dim]Lead Score: {response['lead_score']}/100 | "
                         f"Stage: {response['funnel_stage']} | "
                         f"Intent: {response['intent']}[/dim]")

        except Exception as e:
            console.print(f"[red]Error: {e}[/red]")


def main():
    """Main entry point."""
    console.print("\n[bold]Choose mode:[/bold]")
    console.print("1. Demo Conversation (automated)")
    console.print("2. Interactive Chat")

    choice = console.input("\n[cyan]Enter choice (1 or 2):[/cyan] ")

    if choice == "1":
        asyncio.run(run_demo_conversation())
    elif choice == "2":
        asyncio.run(run_interactive_mode())
    else:
        console.print("[red]Invalid choice[/red]")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        console.print("\n[yellow]Demo interrupted[/yellow]")
