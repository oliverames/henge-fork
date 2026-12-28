import SwiftUI
import UIKit

/// Settings › App Icon. Each case is an Icon Composer document next to this file; the alternates are
/// also listed in project.yml (ASSETCATALOG_COMPILER_ALTERNATE_APPICON_NAMES).
enum AppIconChoice: String, CaseIterable, Identifiable {
    case clean, frosted, sidebar
    var id: String { rawValue }
    var title: String {
        switch self {
        case .clean: return "Clean"
        case .frosted: return "Frosted"
        case .sidebar: return "Sidebar"
        }
    }
    /// What iOS calls it: nil is the app's own icon.
    var alternateName: String? { self == .clean ? nil : "AppIcon" + title }
    var preview: String { "IconPreview" + title }

    @MainActor static var current: AppIconChoice {
        let name = UIApplication.shared.alternateIconName
        return allCases.first { $0.alternateName == name } ?? .clean
    }
}

struct AppIconPicker: View {
    @State private var selected = AppIconChoice.current
    @State private var changing = false
    @State private var failed = false

    var body: some View {
        HStack(alignment: .top) {
            ForEach(AppIconChoice.allCases) { icon in
                Button { choose(icon) } label: {
                    VStack(spacing: 8) {
                        Image(icon.preview).resizable().frame(width: 64, height: 64)
                        Text(icon.title).font(.footnote).foregroundStyle(Desk.text)
                        Image(systemName: icon == selected ? "checkmark.circle.fill" : "circle")
                            .foregroundStyle(icon == selected ? Desk.accentLight : Desk.faint)
                    }
                    .frame(maxWidth: .infinity)
                    .contentShape(Rectangle())
                }
                .buttonStyle(.plain)
                .accessibilityElement(children: .ignore)
                .accessibilityLabel(icon.title)
                .accessibilityAddTraits(icon == selected ? [.isButton, .isSelected] : .isButton)
            }
        }
        .padding(.vertical, 6)
        .alert("Couldn't change the icon", isPresented: $failed) { Button("OK") {} }
    }

    private func choose(_ icon: AppIconChoice) {
        guard icon != selected, !changing else { return }
        changing = true
        Task { @MainActor in
            do { try await UIApplication.shared.setAlternateIconName(icon.alternateName) } catch {
                HengeLog.log("icon", "couldn't change to \(icon.title): \(error)")
                failed = true
            }
            selected = .current
            changing = false
        }
    }
}
