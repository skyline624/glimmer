using System.Text.Json.Nodes;
using Xunit;

namespace Glimmer.Tests;

public sealed class TeamTests
{
    [Theory]
    [InlineData("042", "42")]
    [InlineData("$\\boxed{42}$", "42.")]
    [InlineData("5.0", "5")]
    [InlineData("1,234", "1234")]
    [InlineData("\\dfrac{1}{2}", "\\frac{1}{2}")]
    [InlineData("-\\frac{1}{21}", "-1/21")]
    [InlineData("\\left(1, 2\\right)", "(1,2)")]
    [InlineData("50\\%", "50 %")]
    [InlineData("\\textbf{(B)}", "B")]
    [InlineData("x = 7", "7")]
    [InlineData("Oui", "oui.")]
    public void SameResults(string a, string b) => Assert.Equal(Team.Normal(a), Team.Normal(b));

    [Theory]
    [InlineData("42", "-42")]
    [InlineData("12", "1,2")]
    [InlineData("1/2", "1/3")]
    [InlineData("\\boxed{3} ou \\boxed{5}", "3")]
    public void DifferentResults(string a, string b) => Assert.NotEqual(Team.Normal(a), Team.Normal(b));

    [Theory]
    [InlineData("Donc.\n**RESULT:** 42", "42")]
    [InlineData("RESULT: 1\nerreur\n- RESULT: `2`  \r\n", "2")]
    [InlineData("RESULT:\n```json\n{}\n```", "")]
    [InlineData("rien", "")]
    public void ReadsLastResult(string text, string wanted) => Assert.Equal(wanted, Team.Last(text, "RESULT"));

    [Theory]
    [InlineData("ERROR: step 3 drops a sign\nRESULT: 4", true)]
    [InlineData("ERROR: None.\nRESULT: 4", false)]
    [InlineData("**ERROR:** no error found\nRESULT: 4", false)]
    [InlineData("RESULT: 4", false)]
    public void ChangingResultNeedsNamedError(string text, bool wanted) => Assert.Equal(wanted, Team.Named(text, "ERROR"));

    [Fact]
    public void ParsesOptions()
    {
        Assert.Null(TeamOptions.Parse(null, false)); Assert.Null(TeamOptions.Parse(JsonNode.Parse("false"), true));
        Assert.Equal(8, TeamOptions.Parse(null, true)!.Agents); Assert.Equal(32, TeamOptions.Parse(JsonNode.Parse("32"), false)!.Agents);
        Assert.Equal(1, TeamOptions.Parse(JsonNode.Parse("""{"agents":8,"rounds":1}"""), false)!.Rounds);
        Assert.Throws<BadRequest>(() => TeamOptions.Parse(JsonNode.Parse("4"), false));
        Assert.Throws<BadRequest>(() => TeamOptions.Parse(JsonNode.Parse("\"oui\""), false));
    }
}
